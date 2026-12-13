//! Optional fixed-point, cardinal locomotion for generated arena worlds.
use crate::{Action, Direction, Environment, Observation, Pos, StepResult};
use serde::Serialize;

pub const UNIT: i32 = 1024;
const HALF: i32 = UNIT / 2;
const RADIUS: i32 = UNIT / 8;
const LIMIT: i32 = HALF - RADIUS;
const TOP: i32 = 640;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Surface {
    Stone,
    Mud,
    Ice,
}

// Stable two-by-two patches independent of the simulation's random stream.
pub fn surface(seed: u64, p: Pos) -> Surface {
    let mut z = seed ^ ((p.x as u64 / 2) << 32) ^ (p.y as u64 / 2);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    match (z ^ (z >> 31)) % 5 {
        0 => Surface::Mud,
        1 => Surface::Ice,
        _ => Surface::Stone,
    }
}

impl Surface {
    fn drive(self, speed: i32, input: i32, rain: bool) -> i32 {
        let (thrust, drag) = match self {
            Self::Stone => (448, 160),
            Self::Mud => (352, 256),
            Self::Ice => (256, 32),
        };
        let resistance = if rain { drag / 2 } else { drag };
        let coast = speed.signum() * (speed.abs() - resistance).max(0);
        (coast + input * thrust).clamp(-TOP, TOP)
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Sensors {
    pub offset: [i32; 2],
    pub velocity: [i32; 2],
    pub crossed: Option<Direction>,
    pub contact: bool,
    pub surface: Surface,
    pub rain: bool,
    pub night: bool,
    pub vision: i32,
}

pub struct Motion {
    offset: [i32; 2],
    velocity: [i32; 2],
    crossed: Option<Direction>,
    contact: bool,
    daylight_radius: i32,
}

impl Motion {
    pub fn new(env: &Environment) -> Self {
        Self {
            offset: [0; 2],
            velocity: [0; 2],
            crossed: None,
            contact: false,
            daylight_radius: env.scenario.vision_radius,
        }
    }

    pub fn sensors(&self, env: &Environment) -> Sensors {
        Sensors {
            offset: self.offset,
            velocity: self.velocity,
            crossed: self.crossed,
            contact: self.contact,
            surface: surface(env.seed, env.agent.position),
            rain: ((env.seed % 48 + u64::from(env.step)) % 48) >= 32,
            night: env.step % 64 >= 40,
            vision: env.scenario.vision_radius,
        }
    }

    /// Each command spends one simulation turn. Only actual center crossings
    /// become grid moves. Interactions engage the brake, while wait coasts.
    pub fn step(&mut self, env: &mut Environment, action: Action) -> StepResult {
        let resolved = self.resolve(env, action);
        env.step(resolved)
    }

    pub fn step_for_training(
        &mut self,
        env: &mut Environment,
        action: Action,
    ) -> (Observation, i32) {
        let resolved = self.resolve(env, action);
        env.step_for_training(resolved)
    }

    fn resolve(&mut self, env: &mut Environment, action: Action) -> Action {
        if env.done {
            return action;
        }
        self.crossed = None;
        self.contact = false;
        let resolved = match action {
            Action::Move { direction } => self.integrate(env, Some(direction)),
            Action::Wait => self.integrate(env, None),
            other => {
                self.velocity = [0; 2];
                other
            }
        };
        // Build the returned sensor frame and discoveries with the new light level.
        env.scenario.vision_radius =
            (self.daylight_radius - i32::from((env.step + 1) % 64 >= 40)).max(1);
        resolved
    }

    fn integrate(&mut self, env: &Environment, input: Option<Direction>) -> Action {
        use Direction::*;
        let axis = match input {
            Some(North | South) => 1,
            Some(East | West) => 0,
            None => usize::from(self.velocity[1] != 0),
        };
        let side = 1 - axis;
        let thrust = match input {
            Some(North | West) => -1,
            Some(East | South) => 1,
            None => 0,
        };
        let sensors = self.sensors(env);
        let speed = sensors
            .surface
            .drive(self.velocity[axis], thrust, sensors.rain);
        self.velocity[axis] = speed;
        self.velocity[side] = 0;
        // A cardinal turn brakes the transverse axis and steers toward
        // the lane center before advancing. The body then fits the corridor.
        if input.is_some() {
            self.offset[side] -= self.offset[side].clamp(-256, 256);
        }
        if speed == 0 {
            return Action::Wait;
        }
        let direction = match (axis, speed > 0) {
            (0, true) => East,
            (0, false) => West,
            (_, true) => South,
            (_, false) => North,
        };
        let sign = speed.signum();
        let proposed = self.offset[axis] + speed;
        // TOP < UNIT - RADIUS, so the leading edge can reach at most
        // the adjacent cell. Stop flush with a solid wall or closed gate.
        if proposed * sign > LIMIT && env.blocked(env.agent.position.shifted(direction)) {
            self.offset[axis] = sign * LIMIT;
            self.velocity[axis] = 0;
            self.contact = true;
            return Action::Wait;
        }
        self.offset[axis] = proposed;
        if proposed * sign >= HALF {
            self.offset[axis] -= sign * UNIT;
            self.crossed = Some(direction);
            Action::Move { direction }
        } else {
            Action::Wait
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Direction::*;
    use crate::tests::s;

    #[test]
    fn drag_and_rain_change_coasting_distance() {
        assert!(Surface::Mud.drive(512, 0, false) < Surface::Stone.drive(512, 0, false));
        assert!(Surface::Ice.drive(512, 0, false) > Surface::Stone.drive(512, 0, false));
        for ground in [Surface::Mud, Surface::Ice, Surface::Stone] {
            assert!(ground.drive(512, 0, true) > ground.drive(512, 0, false));
            assert_eq!(ground.drive(-512, 0, true), -ground.drive(512, 0, true));
            assert_eq!(ground.drive(0, 0, true), 0);
        }
    }

    #[test]
    fn partial_thrust_and_coasting_commit_one_cell() {
        let mut env = Environment::new(s(), 0).unwrap();
        let mut body = Motion::new(&env);
        let start = env.agent.position;
        body.step(&mut env, Action::Move { direction: East });
        assert_eq!(env.agent.position, start);
        assert!(body.offset[0] > 0);
        body.velocity = [TOP, 0];
        body.step(&mut env, Action::Wait);
        assert_eq!(body.crossed, Some(East));
        assert_eq!(env.agent.position, start.shifted(East));
        assert_eq!(env.step, 2);
        assert_eq!(env.simulation_time, 2);
        assert_eq!(env.agent.energy, 97);
        body.step(&mut env, Action::Pickup { item_id: None });
        assert_eq!(body.velocity, [0; 2]);
    }

    #[test]
    fn closed_door_blocks_even_at_top_speed_then_open_gate_overrides_wall() {
        let mut env = Environment::new(s(), 0).unwrap();
        let gate = env.agent.position.shifted(East);
        env.scenario.doors[0].position = gate;
        env.scenario.walls.push(gate);
        let mut body = Motion::new(&env);
        for _ in 0..4 {
            body.velocity = [TOP, 0];
            body.step(&mut env, Action::Move { direction: East });
            assert!(body.contact);
            assert_eq!(body.offset[0], LIMIT);
            assert_eq!(body.velocity, [0; 2]);
            assert_eq!(env.agent.position, env.scenario.spawn);
        }
        env.scenario.doors[0].open = true;
        env.scenario.doors[0].locked = false;
        body.step(&mut env, Action::Move { direction: East });
        assert!(!body.contact);
        assert_eq!(env.agent.position, gate);
    }

    #[test]
    fn corners_walls_and_bounds_contain_the_body() {
        for seed in 0..32 {
            let mut env = Environment::new(s(), seed).unwrap();
            let mut body = Motion::new(&env);
            for direction in [
                West, West, North, North, North, North, North, North, East, East, South, West,
                South,
            ] {
                let before = env.agent.position;
                body.step(&mut env, Action::Move { direction });
                let pos = env.agent.position;
                assert!(!env.blocked(pos));
                assert_eq!(pos, body.crossed.map_or(before, |d| before.shifted(d)));
                for (axis, offset) in body.offset.iter().enumerate() {
                    assert!(offset.abs() <= HALF);
                    if offset.abs() > LIMIT {
                        let dirs = [[West, East], [North, South]];
                        assert!(!env.blocked(pos.shifted(dirs[axis][usize::from(*offset > 0)])));
                    }
                }
            }
        }
    }

    #[test]
    fn light_cycle_updates_the_live_view_and_restores_daylight() {
        let mut scenario = s();
        scenario.vision_radius = 2;
        scenario.max_steps = 64;
        let mut env = Environment::new(scenario, 0).unwrap();
        let mut body = Motion::new(&env);
        let day = env.observe().visible_cells.len();
        for tick in 1..=64 {
            let frame = body.step(&mut env, Action::Wait);
            let night = (40..64).contains(&tick);
            assert_eq!(body.sensors(&env).night, night);
            assert_eq!(frame.observation.visible_cells.len() < day, night);
        }
        assert!(env.done);
        let before = body.offset;
        body.step(&mut env, Action::Move { direction: East });
        assert_eq!(body.offset, before);
        assert_eq!(env.step, 64);
    }
}
