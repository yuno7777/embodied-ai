//! In-process PyO3 bindings for `sim-core` eliminating localhost HTTP/JSON overhead.
//!
//! Build locally with:
//! `cd rust/crates/sim-py && maturin develop --release`
mod arena;
mod encoded;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use sim_core::generator::{WorldGenerator, WorldGeneratorConfig};
use sim_core::{Action, Environment, ObservationMode, RewardConfig};

type StepRow = (String, f64, bool, bool, String);
type VectorOutput = (Vec<String>, Vec<f64>, Vec<bool>, Vec<bool>, Vec<String>);

fn parse_mode(mode: &str) -> PyResult<ObservationMode> {
    match mode {
        "minimal" => Ok(ObservationMode::Minimal),
        "normal" => Ok(ObservationMode::Normal),
        "rich" => Ok(ObservationMode::Rich),
        "oracle" => Ok(ObservationMode::Oracle),
        "noisy" => Ok(ObservationMode::Noisy),
        "directional_fov" => Ok(ObservationMode::DirectionalFov),
        "delayed" => Ok(ObservationMode::Delayed),
        _ => Err(PyValueError::new_err(format!(
            "unsupported observation_mode: {mode}"
        ))),
    }
}

#[pyclass]
pub struct PyEmbodiedEnv {
    env: Option<Environment>,
    done: bool,
    observation_mode: ObservationMode,
    reward_config: RewardConfig,
    generator_config: WorldGeneratorConfig,
}

#[pymethods]
impl PyEmbodiedEnv {
    #[new]
    #[pyo3(signature = (observation_mode="normal", generator_config_json=None, reward_config_json=None))]
    fn new(
        observation_mode: &str,
        generator_config_json: Option<&str>,
        reward_config_json: Option<&str>,
    ) -> PyResult<Self> {
        let mode = parse_mode(observation_mode)?;
        let generator_config = match generator_config_json {
            Some(raw) => serde_json::from_str::<WorldGeneratorConfig>(raw)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => WorldGeneratorConfig::default(),
        };
        let reward_config = match reward_config_json {
            Some(raw) => serde_json::from_str::<RewardConfig>(raw)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => RewardConfig::default(),
        };
        Ok(Self {
            env: None,
            done: false,
            observation_mode: mode,
            reward_config,
            generator_config,
        })
    }

    fn reset(&mut self, seed: u64) -> PyResult<(String, String)> {
        let generator = WorldGenerator::new(self.generator_config.clone())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let manifest = generator
            .generate(seed)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let env = Environment::new_with_reward_config(
            manifest.scenario.clone(),
            seed,
            self.observation_mode,
            self.reward_config.clone(),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let obs_json = serde_json::to_string(&env.observe())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let info_json = serde_json::to_string(&serde_json::json!({
            "run_id": env.run_id.to_string(),
            "seed": seed,
            "world_manifest": manifest,
            "reward_config": self.reward_config,
            "observation_mode": self.observation_mode,
        }))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        self.env = Some(env);
        self.done = false;
        Ok((obs_json, info_json))
    }

    fn step(&mut self, action_json: &str) -> PyResult<(String, f64, bool, bool, String)> {
        if self.done {
            return Err(PyRuntimeError::new_err(
                "episode is already done; call reset before stepping again",
            ));
        }
        let env = self
            .env
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("reset must be called before step"))?;
        let action: Action =
            serde_json::from_str(action_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let result = env.step(action);
        self.done = result.done;
        let truncated = result.done
            && matches!(
                result.terminal_reason.as_deref(),
                Some("timeout" | "time_limit" | "client_timeout" | "token_budget_exhausted")
            );
        let terminated = result.done && !truncated;
        let invalid = result.events.iter().any(|e| e.kind == "InvalidAction");
        let obs_json = serde_json::to_string(&result.observation)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let info_json = serde_json::to_string(&serde_json::json!({
            "run_id": env.run_id.to_string(),
            "action_valid": !invalid,
            "terminal_reason": result.terminal_reason,
            "events": result.events,
            "evaluator": {
                "reward_breakdown": result.reward_breakdown,
                "metrics": result.metrics,
                "simulation_time": result.simulation_time,
            }
        }))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((
            obs_json,
            f64::from(result.reward),
            terminated,
            truncated,
            info_json,
        ))
    }
}

#[pyclass]
pub struct PyVecEnv {
    envs: Vec<Option<Environment>>,
    dones: Vec<bool>,
    next_seeds: Vec<u64>,
    num_envs: usize,
    auto_reset: bool,
    observation_mode: ObservationMode,
    reward_config: RewardConfig,
    generator_config: WorldGeneratorConfig,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, observation_mode="normal", auto_reset=true, generator_config_json=None, reward_config_json=None))]
    fn new(
        num_envs: usize,
        observation_mode: &str,
        auto_reset: bool,
        generator_config_json: Option<&str>,
        reward_config_json: Option<&str>,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let mode = parse_mode(observation_mode)?;
        let generator_config = match generator_config_json {
            Some(raw) => serde_json::from_str::<WorldGeneratorConfig>(raw)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => WorldGeneratorConfig::default(),
        };
        let reward_config = match reward_config_json {
            Some(raw) => serde_json::from_str::<RewardConfig>(raw)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => RewardConfig::default(),
        };
        Ok(Self {
            envs: (0..num_envs).map(|_| None).collect(),
            dones: vec![false; num_envs],
            next_seeds: (0..num_envs as u64).collect(),
            num_envs,
            auto_reset,
            observation_mode: mode,
            reward_config,
            generator_config,
        })
    }

    fn reset_all(
        &mut self,
        py: Python<'_>,
        seeds: Vec<u64>,
    ) -> PyResult<(Vec<String>, Vec<String>)> {
        if seeds.len() != self.num_envs {
            return Err(PyValueError::new_err("seeds length must match num_envs"));
        }
        let mode = self.observation_mode;
        let reward_cfg = self.reward_config.clone();
        let gen_cfg = self.generator_config.clone();
        let stride = self.num_envs as u64;

        let built: Result<Vec<(Environment, String, String, u64)>, String> =
            py.allow_threads(|| {
                let generator = WorldGenerator::new(gen_cfg).map_err(|e| e.to_string())?;
                let mut out = Vec::with_capacity(seeds.len());
                for seed in seeds {
                    let manifest = generator.generate(seed).map_err(|e| e.to_string())?;
                    let env = Environment::new_with_reward_config(
                        manifest.scenario.clone(),
                        seed,
                        mode,
                        reward_cfg.clone(),
                    )
                    .map_err(|e| e.to_string())?;
                    let obs = serde_json::to_string(&env.observe()).map_err(|e| e.to_string())?;
                    let info = serde_json::to_string(&serde_json::json!({
                        "run_id": env.run_id.to_string(),
                        "seed": seed,
                        "world_manifest": manifest,
                        "reward_config": reward_cfg,
                        "observation_mode": mode,
                    }))
                    .map_err(|e| e.to_string())?;
                    out.push((env, obs, info, seed + stride));
                }
                Ok(out)
            });

        let built = built.map_err(PyRuntimeError::new_err)?;
        let mut obs_out = Vec::with_capacity(self.num_envs);
        let mut info_out = Vec::with_capacity(self.num_envs);
        for (i, (env, obs, info, next_seed)) in built.into_iter().enumerate() {
            self.envs[i] = Some(env);
            self.dones[i] = false;
            self.next_seeds[i] = next_seed;
            obs_out.push(obs);
            info_out.push(info);
        }
        Ok((obs_out, info_out))
    }

    fn step_all(&mut self, py: Python<'_>, actions_json: Vec<String>) -> PyResult<VectorOutput> {
        if actions_json.len() != self.num_envs {
            return Err(PyValueError::new_err(
                "actions_json length must match num_envs",
            ));
        }
        let actions: Vec<Action> = actions_json
            .iter()
            .map(|raw| {
                serde_json::from_str::<Action>(raw)
                    .map_err(|e| PyValueError::new_err(e.to_string()))
            })
            .collect::<PyResult<_>>()?;

        let auto_reset = self.auto_reset;
        let mode = self.observation_mode;
        let reward_cfg = self.reward_config.clone();
        let gen_cfg = self.generator_config.clone();
        let stride = self.num_envs as u64;
        let envs = &mut self.envs;
        let dones = &mut self.dones;
        let next_seeds = &mut self.next_seeds;

        let stepped: Result<Vec<StepRow>, String> = py.allow_threads(|| {
            let generator = WorldGenerator::new(gen_cfg).map_err(|e| e.to_string())?;
            let mut results = Vec::with_capacity(actions.len());
            for (i, action) in actions.into_iter().enumerate() {
                if dones[i] && !auto_reset {
                    return Err("episode is already done; call reset_all before stepping".into());
                }
                let env = envs[i]
                    .as_mut()
                    .ok_or_else(|| "reset_all must be called before step_all".to_string())?;
                let res = env.step(action);
                let truncated = res.done
                    && matches!(
                        res.terminal_reason.as_deref(),
                        Some(
                            "timeout" | "time_limit" | "client_timeout" | "token_budget_exhausted"
                        )
                    );
                let terminated = res.done && !truncated;
                let invalid = res.events.iter().any(|e| e.kind == "InvalidAction");
                let step_info_val = serde_json::json!({
                    "run_id": env.run_id.to_string(),
                    "action_valid": !invalid,
                    "terminal_reason": res.terminal_reason,
                    "events": res.events,
                    "evaluator": {
                        "reward_breakdown": res.reward_breakdown,
                        "metrics": res.metrics,
                        "simulation_time": res.simulation_time,
                    }
                });
                if res.done && auto_reset {
                    let seed = next_seeds[i];
                    next_seeds[i] = seed + stride;
                    let manifest = generator.generate(seed).map_err(|e| e.to_string())?;
                    let fresh = Environment::new_with_reward_config(
                        manifest.scenario.clone(),
                        seed,
                        mode,
                        reward_cfg.clone(),
                    )
                    .map_err(|e| e.to_string())?;
                    let fresh_obs =
                        serde_json::to_string(&fresh.observe()).map_err(|e| e.to_string())?;
                    let merged_info = serde_json::to_string(&serde_json::json!({
                        "run_id": fresh.run_id.to_string(),
                        "seed": seed,
                        "world_manifest": manifest,
                        "reward_config": reward_cfg,
                        "observation_mode": mode,
                        "final_observation": res.observation,
                        "final_info": step_info_val,
                    }))
                    .map_err(|e| e.to_string())?;
                    envs[i] = Some(fresh);
                    dones[i] = false;
                    results.push((
                        fresh_obs,
                        f64::from(res.reward),
                        terminated,
                        truncated,
                        merged_info,
                    ));
                } else {
                    dones[i] = res.done;
                    let obs_str =
                        serde_json::to_string(&res.observation).map_err(|e| e.to_string())?;
                    let info_str =
                        serde_json::to_string(&step_info_val).map_err(|e| e.to_string())?;
                    results.push((
                        obs_str,
                        f64::from(res.reward),
                        terminated,
                        truncated,
                        info_str,
                    ));
                }
            }
            Ok(results)
        });

        let stepped = stepped.map_err(PyRuntimeError::new_err)?;
        let mut obs_out = Vec::with_capacity(self.num_envs);
        let mut rew_out = Vec::with_capacity(self.num_envs);
        let mut term_out = Vec::with_capacity(self.num_envs);
        let mut trunc_out = Vec::with_capacity(self.num_envs);
        let mut info_out = Vec::with_capacity(self.num_envs);
        for (o, r, tm, tr, inf) in stepped {
            obs_out.push(o);
            rew_out.push(r);
            term_out.push(tm);
            trunc_out.push(tr);
            info_out.push(inf);
        }
        Ok((obs_out, rew_out, term_out, trunc_out, info_out))
    }
}

#[pymodule]
fn sim_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<arena::PyArena>()?;
    m.add_class::<PyEmbodiedEnv>()?;
    m.add_class::<PyVecEnv>()?;
    m.add_class::<encoded::PyEncodedVecEnv>()?;
    Ok(())
}
