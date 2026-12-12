//! Simultaneous two-lane navigation. No actor may see a peer's pending action.
use super::*;
use serde_json::json;
use sim_core::{
    Pos,
    motion::{Motion, UNIT, surface},
};

#[pyclass]
pub struct PyArena {
    lanes: [Environment; 2],
    motion: Option<[Motion; 2]>,
    cooperative: bool,
    hash: String,
}

#[pymethods]
impl PyArena {
    #[new]
    #[pyo3(signature = (seed, config, cooperative, physics=false))]
    fn new(seed: u64, config: &str, cooperative: bool, physics: bool) -> PyResult<Self> {
        let cfg = serde_json::from_str(config).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let world = WorldGenerator::new(cfg)
            .and_then(|g| g.generate(seed))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let lane = || {
            Environment::new(world.scenario.clone(), seed)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        };
        let lanes = [lane()?, lane()?];
        Ok(Self {
            motion: physics.then(|| lanes.each_ref().map(Motion::new)),
            lanes,
            cooperative,
            hash: world.world_hash,
        })
    }

    fn observe(&self) -> String {
        let mut public = json!([self.lanes[0].observe(), self.lanes[1].observe()]);
        if let Some(motion) = &self.motion {
            for (i, body) in motion.iter().enumerate() {
                public[i]["motion"] = json!(body.sensors(&self.lanes[i]));
            }
        }
        public.to_string()
    }

    fn snapshot(&self) -> String {
        let mut view =
            json!({"hash":self.hash,"states":[self.lanes[0].snapshot(),self.lanes[1].snapshot()]});
        if let Some(motion) = &self.motion {
            for (i, body) in motion.iter().enumerate() {
                view["states"][i]["motion"] = json!(body.sensors(&self.lanes[i]));
            }
        }
        view.to_string()
    }

    /// Observer metadata. Never include the full terrain map in policy inputs.
    fn terrain(&self) -> PyResult<String> {
        if self.motion.is_none() {
            return Err(PyValueError::new_err("enable physics for terrain"));
        }
        let env = &self.lanes[0];
        let rows: Vec<Vec<_>> = (0..env.scenario.height)
            .map(|y| {
                (0..env.scenario.width)
                    .map(|x| surface(env.seed, Pos { x, y }))
                    .collect()
            })
            .collect();
        Ok(json!({"unit":UNIT,"tiles":rows}).to_string())
    }

    fn step(&mut self, actions: &str) -> PyResult<String> {
        let pair: [Option<Action>; 2] =
            serde_json::from_str(actions).map_err(|e| PyValueError::new_err(e.to_string()))?;
        if self.lanes.iter().all(|env| env.done) {
            return Err(PyRuntimeError::new_err("match is over"));
        }
        for (env, action) in self.lanes.iter().zip(&pair) {
            if env.done != action.is_none() {
                return Err(PyValueError::new_err(
                    "submit one action per live lane and null for finished lanes",
                ));
            }
            match action {
                None
                | Some(
                    Action::Move { .. }
                    | Action::Wait
                    | Action::Inspect { .. }
                    | Action::Open { .. },
                ) => (),
                Some(Action::Pickup { item_id: Some(id) }) if id.ends_with("_key") => (),
                _ => {
                    return Err(PyValueError::new_err(
                        "arena only supports navigation and keys",
                    ));
                }
            }
        }
        let mut rewards = [0; 2];
        for (i, action) in pair.into_iter().enumerate() {
            if let Some(a) = action {
                rewards[i] = match &mut self.motion {
                    Some(bodies) => bodies[i].step(&mut self.lanes[i], a),
                    None => self.lanes[i].step(a),
                }
                .reward;
            }
        }
        if self.cooperative {
            // Share the keyring and unlocked doors after both transitions.
            // Positions, vitals and termination remain per player.
            let [src, dst] = &mut self.lanes;
            {
                for key in &src.agent.inventory {
                    if !dst.agent.inventory.contains(key) {
                        dst.agent.inventory.push(key.clone());
                    }
                }
                src.agent.inventory.clone_from(&dst.agent.inventory);
                for (left, right) in src.scenario.doors.iter_mut().zip(&mut dst.scenario.doors) {
                    if left.open || right.open {
                        left.open = true;
                        right.open = true;
                        left.locked = false;
                        right.locked = false;
                    }
                }
            }
        }
        Ok(json!(rewards).to_string())
    }
}
