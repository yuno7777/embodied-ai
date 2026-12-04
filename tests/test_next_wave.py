"""Unit & smoke tests for obstacle-aware masking, vectorized trainers, offline BC,
world-model MPC planner, and OOD generalization matrix.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from embodied_ai.dqn import DuelingDQNConfig, DuelingDQNPolicy, train_dueling_dqn_vec
from embodied_ai.evaluator import evaluate_policy
from embodied_ai.observation_encoder import (
    EncodedEnvWrapper,
    ObservationEncoder,
    ObservationEncoderConfig,
    discrete_action_mask,
)
from embodied_ai.offline_rl import BehaviorCloningPolicy, train_behavior_cloning
from embodied_ai.ood import OODCondition, run_ood_matrix
from embodied_ai.ppo import MaskedPPOConfig, MaskedPPOPolicy, train_masked_ppo_vec
from embodied_ai.schemas import ActionRequest
from embodied_ai.world_model import LinearWorldModel, MPCWorldModelPlanner


def _obs(*, mode: str = "normal", wall_north: bool = True) -> dict[str, Any]:
    cells: list[dict[str, Any]] = [
        {"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": []},
        {"relative_position": {"x": 1, "y": 0}, "terrain": "floor", "entities": []},
        {"relative_position": {"x": 0, "y": 1}, "terrain": "floor", "entities": [{"id": "d1", "type": "door", "state": "open"}]},
    ]
    if wall_north:
        cells.append({"relative_position": {"x": 0, "y": -1}, "terrain": "wall", "entities": []})
    return {
        "protocol_version": 1,
        "run_id": "wave-test",
        "step": 0,
        "observation_mode": mode,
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
        "visible_cells": cells,
        "recent_events": ["Movement completed."],
        "allowed_action_types": ["move", "inspect", "wait"],
    }


class _FastEnv:
    def __init__(self, mode: str = "normal") -> None:
        self._mode = mode
        self._step = 0
        self._seed = 0

    def __enter__(self) -> _FastEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def close(self) -> None:
        pass

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step = 0
        self._seed = seed
        mode = (options or {}).get("observation_mode", self._mode)
        return _obs(mode=mode), {"run_id": f"f-{seed}", "seed": seed}

    def step(self, _action: ActionRequest | dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 2
        escaped = done and (self._seed % 2 == 0)
        return (
            _obs(mode=self._mode),
            5.0 if escaped else -1.0,
            done and escaped,
            done and not escaped,
            {
                "run_id": f"f-{self._seed}",
                "action_valid": True,
                "terminal_reason": "escaped" if escaped else ("timeout" if done else None),
                "events": [],
                "evaluator": {"metrics": {"invalid_actions": 0, "exploration_coverage": 0.5, "resource_efficiency": 0.8}},
            },
        )


def test_obstacle_aware_mask_blocks_wall_and_keeps_open_door_passable():
    mask = discrete_action_mask(_obs(wall_north=True))
    assert mask[0] == 0.0  # north is wall -> masked
    assert mask[1] == 1.0  # south is open door -> passable
    assert mask[2] == 1.0  # east is floor -> passable
    assert mask[3] == 1.0  # west is unobserved -> treated as passable


def test_vectorized_dqn_and_ppo_trainers():
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    probe = EncodedEnvWrapper(_FastEnv(), encoder=enc, use_slam_memory=True, slam_radius=2)
    obs_dim = probe.observation_dim
    probe.close()

    dqn = DuelingDQNPolicy(DuelingDQNConfig(obs_dim=obs_dim, hidden_dim=16), seed=0)
    dqn_stats = train_dueling_dqn_vec(
        _FastEnv,
        dqn,
        num_envs=2,
        total_env_steps=12,
        encoder=enc,
        use_slam_memory=True,
        slam_radius=2,
        replay_capacity=32,
        batch_size=4,
        warmup_steps=4,
    )
    assert dqn_stats["env_steps"] == 12.0 and dqn_stats["optim_steps"] >= 1.0 and dqn_stats["completed_episodes"] >= 4.0

    ppo = MaskedPPOPolicy(MaskedPPOConfig(obs_dim=obs_dim, hidden_dim=16, rollout_steps=8, update_epochs=2, minibatch_size=4), seed=0)
    ppo_stats = train_masked_ppo_vec(
        _FastEnv,
        ppo,
        num_envs=2,
        total_env_steps=16,
        encoder=enc,
        use_slam_memory=True,
        slam_radius=2,
    )
    assert ppo_stats["env_steps"] == 16.0 and ppo_stats["updates"] >= 1.0


def test_behavior_cloning_train_save_load_and_eval(tmp_path: Path):
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    records = [
        {
            "run_id": "bc-1",
            "step": step,
            "observation": _obs(),
            "next_observation": _obs(),
            "chosen_action": {"type": "move", "direction": "east"},
            "reward": 1.0,
            "done": step == 8,
            "terminal_reason": "escaped" if step == 8 else None,
        }
        for step in range(1, 9)
    ]
    policy, stats = train_behavior_cloning(records, encoder=enc, hidden_dim=16, epochs=15, batch_size=4, learning_rate=1e-2)
    assert stats["samples"] == 8.0 and stats["final_accuracy"] >= 0.75

    ckpt = policy.save(tmp_path / "bc.json")
    restored = BehaviorCloningPolicy.load(ckpt)
    eval_report = evaluate_policy(_FastEnv, restored, seeds=[0, 1], max_steps=4, encoder=enc)
    assert eval_report["policy"] == "behavior_cloning" and eval_report["episodes"] == 2


def test_linear_world_model_and_mpc_planner():
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    wm = LinearWorldModel(obs_dim=enc.feature_dim)
    rng = np.random.default_rng(0)
    obs = rng.uniform(0.0, 1.0, size=(32, enc.feature_dim)).astype(np.float32)
    acts = rng.integers(0, 9, size=(32,), dtype=np.int64)
    next_obs = np.clip(obs + 0.01, 0.0, 1.0).astype(np.float32)
    rewards = np.where(acts == 2, 1.0, -0.1).astype(np.float32)  # east (2) gives high reward

    fit_stats = wm.fit(obs, acts, next_obs, rewards)
    assert np.isfinite(fit_stats["obs_mse"]) and fit_stats["reward_mse"] < 0.05

    planner = MPCWorldModelPlanner(wm, encoder=enc, horizon=2, num_rollouts=8, seed=0)
    decision = planner.decide(_obs())
    assert decision.action.type == "move" and decision.action.direction == "east"
    assert decision.agent_metadata is not None and decision.agent_metadata.planner is not None
    assert decision.agent_metadata.planner.name == "mpc_world_model"
    assert decision.agent_metadata.planner.expanded_nodes is not None and decision.agent_metadata.planner.expanded_nodes > 0


def test_ood_shift_matrix_writes_json_and_markdown(tmp_path: Path):
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    policy = DuelingDQNPolicy(DuelingDQNConfig(obs_dim=enc.feature_dim, hidden_dim=16), seed=0)
    conditions = [
        OODCondition("in_dist", "baseline", "normal", None),
        OODCondition("noisy_shift", "sensor_shift", "noisy", None),
    ]
    report = run_ood_matrix(
        lambda mode: _FastEnv(mode=mode),
        policy,
        seeds=[0, 1],
        conditions=conditions,
        max_steps=4,
        encoder=enc,
        output_dir=tmp_path / "ood",
    )
    assert len(report["conditions"]) == 2
    assert report["conditions"][0]["delta_success_rate"] == 0.0
    assert (tmp_path / "ood" / "ood_matrix.json").is_file()
    assert (tmp_path / "ood" / "ood_matrix.md").is_file()
