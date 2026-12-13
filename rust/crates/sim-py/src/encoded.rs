//! Training transport for the default public ObservationEncoder layout.
//! No snapshot or evaluator fields enter the policy input.
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, ndarray::Array2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use rayon::prelude::*;
use sim_core::{
    Action, Direction, Environment, Observation, ObservationMode, RewardConfig,
    generator::{WorldGenerator, WorldGeneratorConfig},
    motion::{Motion, Surface, UNIT},
};

const DIM: usize = 10 + 7 * 49;
const ACTIONS: usize = 9;
const GRID_WIDTH: usize = DIM + ACTIONS + 3;
const MOTION_DIM: usize = 15;
type Choices = [Option<Action>; ACTIONS];
const DIRS: [Direction; 4] = [
    Direction::North,
    Direction::South,
    Direction::East,
    Direction::West,
];

fn encode(
    obs: &Observation,
    row: &mut [f32],
    env: &Environment,
    motion: Option<&Motion>,
    key_actions: bool,
    water_actions: bool,
) -> Choices {
    if let Some(body) = motion {
        let m = body.sensors(env);
        let extra = &mut row[DIM..DIM + MOTION_DIM];
        for (dst, value) in extra.iter_mut().zip(m.offset.into_iter().chain(m.velocity)) {
            *dst = value as f32 / UNIT as f32;
        }
        for (i, surface) in [Surface::Stone, Surface::Mud, Surface::Ice]
            .into_iter()
            .enumerate()
        {
            extra[4 + i] = (m.surface == surface) as u8 as f32;
        }
        extra[7] = m.contact as u8 as f32;
        for (i, direction) in DIRS.into_iter().enumerate() {
            extra[8 + i] = (m.crossed == Some(direction)) as u8 as f32;
        }
        extra[12] = m.rain as u8 as f32;
        extra[13] = m.night as u8 as f32;
        extra[14] = m.vision as f32 / 2.;
    }
    let agent = &obs.agent;
    row[0] = agent.health as f32 / 100.;
    row[1] = agent.energy as f32 / 100.;
    row[2] = agent.hydration as f32 / 100.;
    let capacity = if agent.max_inventory == 0 {
        4
    } else {
        agent.max_inventory
    };
    row[3] = (agent.inventory.len() as f32 / capacity as f32).min(1.);
    row[4] = agent
        .inventory
        .iter()
        .any(|s| s.to_lowercase().contains("key")) as u8 as f32;
    row[5] = (agent.status_effects.len() as f32 / 4.).min(1.);
    let allowed = |name: &str| obs.allowed_action_types.iter().any(|s| s == name);
    let mut choices: Choices = std::array::from_fn(|_| None);
    for (i, direction) in DIRS.into_iter().enumerate() {
        if agent.facing == direction {
            row[6 + i] = 1.;
        }
        if allowed("move") {
            choices[i] = Some(Action::Move { direction });
        }
    }
    if allowed("inspect") {
        choices[4] = Some(Action::Inspect { target_id: None });
    }
    if allowed("wait") {
        choices[5] = Some(Action::Wait);
    }
    let mut open = None;
    let mut pickup = None;
    for cell in &obs.visible_cells {
        let (x, y) = (cell.relative_position.x, cell.relative_position.y);
        if !(-3..=3).contains(&x) || !(-3..=3).contains(&y) {
            continue;
        }
        let k = 10 + ((y + 3) * 7 + x + 3) as usize;
        row[k] = 1.;
        let wall = cell.terrain == "wall";
        row[k + if wall { 49 } else { 98 }] = 1.;
        let mut blocked = wall;
        for entity in &cell.entities {
            let state = entity.state.as_deref();
            match entity.kind.as_str() {
                "door" | "container" => {
                    let is_open = state == Some("open");
                    blocked |= entity.kind == "door" && !is_open;
                    row[k + 196] = row[k + 196].max(if is_open { 0.5 } else { 1. });
                    // Key navigation uses only public generated-world names and inventory.
                    // An open case must never take priority over an unlockable gate.
                    if x.abs() + y.abs() <= 1
                        && (!key_actions
                            || (entity.kind == "door"
                                && !is_open
                                && agent.inventory.iter().any(|key| {
                                    matches!(
                                        (entity.id.as_str(), key.as_str()),
                                        ("service_door", "service_key")
                                            | ("vault_door", "vault_key")
                                            | ("exit", "exit_key")
                                    )
                                })))
                    {
                        // Match public_action_candidates sorting by kind then ID.
                        let key = (&entity.kind, &entity.id);
                        if open.is_none_or(|prev| key < prev) {
                            open = Some(key);
                        }
                    }
                }
                "item" => {
                    row[k + 147] = 1.;
                    if water_actions
                        && x == 0
                        && y == 0
                        && entity.id == "water"
                        && allowed("pickup")
                        && agent.inventory.len() < capacity
                    {
                        choices[8] = Some(Action::Pickup {
                            item_id: Some(entity.id.clone()),
                        });
                    }
                    if x == 0
                        && y == 0
                        && (!key_actions || entity.id.ends_with("_key"))
                        && pickup.is_none_or(|prev| &entity.id < prev)
                    {
                        pickup = Some(&entity.id);
                    }
                }
                "hazard" => {
                    row[k + 245] =
                        row[k + 245].max(if state == Some("inactive") { 0.25 } else { 1. })
                }
                "npc" => row[k + 294] = 1.,
                _ => (),
            }
        }
        if blocked {
            match (x, y) {
                (0, -1) => choices[0] = None,
                (0, 1) => choices[1] = None,
                (1, 0) => choices[2] = None,
                (-1, 0) => choices[3] = None,
                _ => (),
            }
        }
    }
    if allowed("open") {
        choices[6] = open.map(|(_, id)| Action::Open {
            target_id: id.clone(),
        });
    }
    if allowed("pickup") {
        choices[7] = pickup.map(|id| Action::Pickup {
            item_id: Some(id.clone()),
        });
    }
    if water_actions && allowed("use_item") && agent.inventory.iter().any(|id| id == "water") {
        choices[8] = Some(Action::UseItem {
            item_id: "water".into(),
        });
    }
    if !key_actions && allowed("use_item") {
        choices[8] = agent.inventory.iter().min().map(|id| Action::UseItem {
            item_id: id.clone(),
        });
    }
    let mask = row.len() - ACTIONS - 3;
    for (i, action) in choices.iter().enumerate() {
        row[mask + i] = action.is_some() as u8 as f32;
    }
    choices
}

struct Lane {
    env: Environment,
    motion: Option<Motion>,
    key_actions: bool,
    choices: Choices,
    trace: Vec<u8>,
    refill: u8,
    water_actions: bool,
}

impl Lane {
    fn advance(&mut self, slot: usize, row: &mut [f32]) {
        // Apply after the policy chose action 100, including during trace replay.
        if self.refill > 0 && self.env.step == 99 {
            self.env.agent.hydration = (self.env.agent.hydration + i32::from(self.refill)).min(100);
        }
        let action = self.choices[slot].take().expect("validated action");
        let width = row.len();
        let (observation, reward) = match &mut self.motion {
            Some(body) => body.step_for_training(&mut self.env, action),
            None => self.env.step_for_training(action),
        };
        self.trace.push(slot as u8);
        self.choices = encode(
            &observation,
            row,
            &self.env,
            self.motion.as_ref(),
            self.key_actions,
            self.water_actions,
        );
        let truncated = self.env.done
            && matches!(
                self.env.terminal_reason.as_deref(),
                Some("timeout" | "time_limit" | "client_timeout" | "token_budget_exhausted")
            );
        row[width - 3] = reward as f32;
        row[width - 2] = (self.env.done && !truncated) as u8 as f32;
        row[width - 1] = truncated as u8 as f32;
    }
    fn valid(&self, slot: usize) -> bool {
        !self.env.done && slot < ACTIONS && self.choices[slot].is_some()
    }
}

#[pyclass]
pub struct PyEncodedVecEnv {
    generator: WorldGenerator,
    mode: ObservationMode,
    physics: bool,
    key_actions: bool,
    rewards: RewardConfig,
    refill: u8,
    water_actions: bool,
    lanes: Vec<Lane>,
    size: usize,
}

impl PyEncodedVecEnv {
    fn width(&self) -> usize {
        GRID_WIDTH + if self.physics { MOTION_DIM } else { 0 }
    }

    fn build(&self, seed: u64, trace: &[u8]) -> Result<(Lane, Vec<f32>), String> {
        let manifest = self.generator.generate(seed).map_err(|e| e.to_string())?;
        let env = Environment::new_with_reward_config(
            manifest.scenario,
            seed,
            self.mode,
            self.rewards.clone(),
        )
        .map_err(|e| e.to_string())?;
        let width = self.width();
        let motion = self.physics.then(|| Motion::new(&env));
        let mut row = vec![0.; width];
        let choices = encode(
            &env.observe(),
            &mut row,
            &env,
            motion.as_ref(),
            self.key_actions,
            self.water_actions,
        );
        let mut lane = Lane {
            env,
            motion,
            key_actions: self.key_actions,
            choices,
            trace: vec![],
            refill: self.refill,
            water_actions: self.water_actions,
        };
        for &slot in trace {
            if !lane.valid(slot as usize) {
                return Err("incompatible action trace".into());
            }
            row.fill(0.);
            lane.advance(slot as usize, &mut row);
        }
        row[width - 3..].fill(0.);
        Ok((lane, row))
    }
}

#[pymethods]
impl PyEncodedVecEnv {
    #[new]
    #[pyo3(signature=(num_envs, observation_mode="normal", generator_config_json=None, reward_config_json=None, physics=false, key_actions=false, *, evaluation_refill=0, water_actions=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        observation_mode: &str,
        generator_config_json: Option<&str>,
        reward_config_json: Option<&str>,
        physics: bool,
        key_actions: bool,
        evaluation_refill: u8,
        water_actions: bool,
    ) -> PyResult<Self> {
        if water_actions && (!physics || !key_actions || evaluation_refill != 0) {
            return Err(PyValueError::new_err(
                "water actions require key-action physics without a refill",
            ));
        }
        if evaluation_refill > 99 || (evaluation_refill > 0 && !(physics && key_actions)) {
            return Err(PyValueError::new_err(
                "use 0..99 refill units with key-action physics",
            ));
        }
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be positive"));
        }
        if physics && observation_mode != "normal" {
            return Err(PyValueError::new_err(
                "physics requires normal observations",
            ));
        }
        let cfg: WorldGeneratorConfig = generator_config_json
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .unwrap_or_default();
        let rewards = reward_config_json
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .unwrap_or_default();
        Ok(Self {
            generator: WorldGenerator::new(cfg)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            mode: super::parse_mode(observation_mode)?,
            physics,
            key_actions,
            rewards,
            refill: evaluation_refill,
            water_actions,
            lanes: Vec::new(),
            size: num_envs,
        })
    }

    // Rebuild only selected lanes. Commit after every generation and trace succeeds.
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
        states: Vec<(u64, Vec<u8>)>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if indices.len() != states.len()
            || indices.iter().any(|i| *i >= self.size)
            || indices.windows(2).any(|w| w[0] >= w[1])
            || (self.lanes.is_empty() && indices.len() != self.size)
        {
            return Err(PyValueError::new_err(
                "expected sorted distinct lane indices and matching seeds, initially all lanes",
            ));
        }
        let built = py
            .allow_threads(|| {
                states
                    .par_iter()
                    .map(|(seed, trace)| self.build(*seed, trace))
                    .collect::<Result<Vec<_>, _>>()
            })
            .map_err(PyRuntimeError::new_err)?;
        let mut rows = Array2::zeros((indices.len(), self.width()));
        for ((i, (lane, row)), mut dest) in
            indices.into_iter().zip(built).zip(rows.outer_iter_mut())
        {
            if i == self.lanes.len() {
                self.lanes.push(lane);
            } else {
                self.lanes[i] = lane;
            }
            dest.as_slice_mut().unwrap().copy_from_slice(&row);
        }
        Ok(rows.into_pyarray(py))
    }

    #[pyo3(signature = (actions, *, parallel=true))]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        // Own the tiny index vector before releasing the GIL. A caller may mutate its array.
        let slots = actions.as_slice()?.to_vec();
        if self.lanes.len() != self.size
            || slots.len() != self.size
            || self
                .lanes
                .iter()
                .zip(&slots)
                .any(|(lane, &s)| !lane.valid(s as usize))
        {
            return Err(PyValueError::new_err(
                "reset all completed lanes and submit one valid action per lane",
            ));
        }
        let width = self.width();
        let mut data = vec![0f32; width * self.size];
        py.allow_threads(|| {
            if !parallel || self.size < 8 || rayon::current_num_threads() == 1 {
                for ((lane, slot), row) in self
                    .lanes
                    .iter_mut()
                    .zip(&slots)
                    .zip(data.chunks_mut(width))
                {
                    lane.advance(*slot as usize, row);
                }
            } else {
                self.lanes
                    .par_iter_mut()
                    .zip(&slots)
                    .zip(data.par_chunks_mut(width))
                    .for_each(|((lane, slot), row)| lane.advance(*slot as usize, row));
            }
        });
        Ok(Array2::from_shape_vec((self.size, width), data)
            .unwrap()
            .into_pyarray(py))
    }

    /// Permanently shrink a draining batch, preserving the order of live lanes.
    fn discard_finished(&mut self) -> PyResult<()> {
        if self.lanes.iter().all(|lane| lane.env.done) {
            return Err(PyValueError::new_err("expected at least one live lane"));
        }
        self.lanes.retain(|lane| !lane.env.done);
        self.size = self.lanes.len();
        Ok(())
    }

    /// Structured public input for the map planner, with no researcher snapshot.
    fn public_observation(&self, index: usize) -> PyResult<String> {
        let lane = self
            .lanes
            .get(index)
            .ok_or_else(|| PyValueError::new_err("reset the requested lane first"))?;
        let mut obs = serde_json::json!(lane.env.observe());
        if let Some(body) = &lane.motion {
            obs["motion"] = serde_json::json!(body.sensors(&lane.env));
        }
        Ok(obs.to_string())
    }

    /// Only expose completed-lane milestones, never a live policy input.
    fn survival_events(&self, index: usize) -> PyResult<Vec<(String, u32)>> {
        let lane = self
            .lanes
            .get(index)
            .filter(|lane| lane.env.done)
            .ok_or_else(|| PyValueError::new_err("expected a completed lane"))?;
        Ok(lane
            .env
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind.as_str(),
                    "ItemPickedUp" | "DoorOpened" | "DehydrationDamage" | "ItemConsumed"
                )
            })
            .map(|e| (e.kind.clone(), e.step))
            .collect())
    }

    // Evaluator metadata stays out of the numeric policy matrix.
    fn terminal_reasons(&self) -> Vec<Option<String>> {
        self.lanes
            .iter()
            .map(|lane| lane.env.terminal_reason.clone())
            .collect()
    }

    fn state(&self) -> Vec<(u64, Vec<u8>)> {
        self.lanes
            .iter()
            .map(|lane| (lane.env.seed, lane.trace.clone()))
            .collect()
    }
}
