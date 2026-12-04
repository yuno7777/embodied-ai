"""Unit & smoke tests for V2.1 wave: FastVecEnv fallback, SLAM curiosity bonus,
NStepTransitionAccumulator, EnsembleWorldModel + uncertainty-aware MPC,
Maze wrappers + MazeRolloutRunner, Delayed observation schema, and Experiment Registry.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from embodied_ai.environment import EmbodiedEnvConfig
from embodied_ai.experiments import ExperimentManifest
from embodied_ai.fast_env import make_vec_env
from embodied_ai.logging_utils import JsonlMetricLogger
from embodied_ai.maze_bridge import (
    EmbodiedMazeEnv,
    KPILoggingMazeWrapper,
    MazeRolloutRunner,
    RewardScalingMazeWrapper,
)
from embodied_ai.observation_encoder import EncodedEnvWrapper, ObservationEncoder, ObservationEncoderConfig
from embodied_ai.registry import list_experiments, prune_old_runs
from embodied_ai.replay_buffer import NStepTransitionAccumulator, PrioritizedReplayBuffer
from embodied_ai.schemas import ActionRequest
from embodied_ai.slam_memory import EgocentricSLAMConfig, EgocentricSLAMMemory
from embodied_ai.world_model import EnsembleWorldModel, MPCWorldModelPlanner


def _obs() -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "v21-test",
        "step": 0,
        "observation_mode": "delayed",
        "agent": {
            "facing": "east",
            "health": 100,
            "energy": 90,
            "hydration": 90,
            "inventory": [],
            "max_inventory": 4,
            "max_inventory_weight": 10,
            "status_effects": [],
        },
        "goal": "Escape",
        "visible_cells": [
            {"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": []},
            {"relative_position": {"x": 1, "y": 0}, "terrain": "floor", "entities": []},
        ],
        "recent_events": ["Movement completed."],
        "allowed_action_types": ["move", "inspect", "wait"],
    }


class _StepEnv:
    def __init__(self) -> None:
        self._step = 0
        self._seed = 0

    def __enter__(self) -> _StepEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def close(self) -> None:
        pass

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step = 0
        self._seed = seed
        return _obs(), {"run_id": f"s-{seed}", "world_manifest": {"validation": {"optimal_steps": 2}}}

    def step(self, _action: ActionRequest | dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 2
        return (
            _obs(),
            5.0 if done else -1.0,
            done,
            False,
            {
                "run_id": f"s-{self._seed}",
                "action_valid": True,
                "terminal_reason": "escaped" if done else None,
                "events": [{"type": "DoorOpened"}] if done else [],
            },
        )


def test_delayed_mode_and_fast_vec_env_fallback():
    cfg = EmbodiedEnvConfig(observation_mode="delayed")
    assert cfg.observation_mode == "delayed"
    vec = make_vec_env(num_envs=2, config=cfg, prefer_native=False)
    assert vec.num_envs == 2
    vec.close()


def test_slam_intrinsic_curiosity_bonus_decays_with_revisits():
    slam = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=2))
    slam.reset(_obs())
    b1 = slam.intrinsic_bonus(beta=0.5)
    assert b1 == pytest.approx(0.5)
    slam.update(ActionRequest(type="wait"), _obs(), action_valid=True)
    b2 = slam.intrinsic_bonus(beta=0.5)
    assert b2 < b1 and b2 == pytest.approx(0.5 / np.sqrt(2.0))

    with EncodedEnvWrapper(_StepEnv(), use_slam_memory=True, slam_radius=2, intrinsic_reward_coef=0.5) as env:
        env.reset(seed=0)
        _, reward, _, _, info = env.step(ActionRequest(type="move", direction="east"))
        assert info["raw_reward"] == -1.0
        assert info["intrinsic_reward"] > 0.0
        assert reward == pytest.approx(-1.0 + info["intrinsic_reward"])


def test_n_step_transition_accumulator_computes_exact_discounted_returns():
    buf = PrioritizedReplayBuffer(capacity=16, obs_dim=2, num_actions=3)
    acc = NStepTransitionAccumulator(buf, n_step=2, discount=0.5)
    s0 = np.array([0.0, 0.0], dtype=np.float32)
    s1 = np.array([1.0, 0.0], dtype=np.float32)
    s2 = np.array([2.0, 0.0], dtype=np.float32)

    assert acc.add(s0, 0, 1.0, s1, terminated=False, truncated=False) == 0
    # Step 2 completes 2-step transition for s0 (r = 1.0 + 0.5*2.0 = 2.0) and flushes s1 (r = 2.0, term=True)
    assert acc.add(s1, 1, 2.0, s2, terminated=True, truncated=False) == 2
    assert len(buf) == 2
    assert float(buf._rewards[0]) == pytest.approx(2.0)
    assert bool(buf._terminated[0]) is True
    assert float(buf._rewards[1]) == pytest.approx(2.0)


def test_ensemble_world_model_and_uncertainty_aware_mpc():
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    ens = EnsembleWorldModel(obs_dim=enc.feature_dim, num_models=4, seed=0)
    rng = np.random.default_rng(1)
    obs = rng.uniform(0.0, 1.0, size=(40, enc.feature_dim)).astype(np.float32)
    acts = rng.integers(0, 9, size=(40,), dtype=np.int64)
    next_obs = np.clip(obs + 0.02, 0.0, 1.0).astype(np.float32)
    rewards = np.where(acts == 2, 1.5, -0.2).astype(np.float32)

    stats = ens.fit(obs, acts, next_obs, rewards)
    assert stats["num_models"] == 4.0 and np.isfinite(stats["mean_reward_mse"])
    _, mean_r, std_r = ens.predict_with_uncertainty(obs[:4], acts[:4])
    assert mean_r.shape == (4,) and std_r.shape == (4,) and np.all(std_r >= 0.0)

    planner = MPCWorldModelPlanner(ens, encoder=enc, horizon=2, num_rollouts=8, uncertainty_coef=-0.25, seed=0)
    decision = planner.decide(_obs())
    assert decision.action.type == "move" and decision.action.direction == "east"


def test_maze_wrappers_and_rollout_runner(tmp_path: Path):
    log_path = tmp_path / "maze_kpis.jsonl"
    with JsonlMetricLogger(log_path) as logger:
        with KPILoggingMazeWrapper(RewardScalingMazeWrapper(EmbodiedMazeEnv(_StepEnv()), scale=0.5), logger) as env:
            env.reset(seed=0)
            _, r1, _, _, info1 = env.step({"action": 2})
            assert r1 == pytest.approx(-0.5) and info1["raw_reward"] == -1.0
            _, r2, term2, _, _ = env.step({"action": 2})
            assert term2 and r2 == pytest.approx(2.5)
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1

    runner = MazeRolloutRunner(lambda: EmbodiedMazeEnv(_StepEnv()))
    res = runner.evaluate(lambda _obs: {"action": 2}, seeds=[0, 1], max_steps=4)
    assert res["kpis"]["episodes"] == 2
    assert res["kpis"]["escape_rate"] == pytest.approx(1.0)
    assert res["inference_hz"] is not None and res["inference_hz"] > 0.0


def test_experiment_registry_and_pruning(tmp_path: Path):
    manifest = ExperimentManifest(
        scenario_id="survival_room",
        seed=42,
        provider="scripted",
        observation_mode="normal",
        memory_mode="none",
        memory_window=1,
    )
    manifest.persist(tmp_path)
    listed = list_experiments(tmp_path)
    assert len(listed) == 1 and listed[0]["valid"] is True and listed[0]["provider"] == "scripted"

    for i in range(4):
        (tmp_path / f"run-{i}.trajectory.jsonl").write_text("{}\n", encoding="utf-8")
    dry = prune_old_runs(tmp_path, keep_latest=2, dry_run=True)
    assert dry["kept"] == 2 and len(dry["pruned"]) == 3  # 4 jsonl + 1 experiment.json - 2 kept = 3
    applied = prune_old_runs(tmp_path, keep_latest=2, dry_run=False)
    assert applied["kept"] == 2 and len(applied["pruned"]) == 3
