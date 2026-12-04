"""Fast CPU unit & smoke tests for observation encoding, replay buffer, RL policies,
checkpoint resume, environment contracts, experiment configs, and deterministic evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from embodied_ai import environment
from embodied_ai.environment import EmbodiedEnv
from embodied_ai.evaluator import evaluate_policy
from embodied_ai.experiment_config import (
    TrainingExperimentConfig,
    load_training_config,
    snapshot_training_config,
)
from embodied_ai.learning import (
    MLPQConfig,
    MLPQPolicy,
    TabularQConfig,
    TabularQPolicy,
    train_mlp_q,
    train_tabular_q,
)
from embodied_ai.observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    NUM_GRID_CHANNELS,
    NUM_SCALAR_FEATURES,
    EncodedEnvWrapper,
    FrameStack,
    ObservationEncoder,
    ObservationEncoderConfig,
    discrete_action_mask,
)
from embodied_ai.replay_buffer import ReplayBuffer
from embodied_ai.schemas import ActionRequest


def _sample_observation(
    *,
    health: int = 80,
    energy: int = 60,
    hydration: int = 90,
    facing: str = "east",
    inventory: list[str] | None = None,
    entities_at_origin: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "test-run",
        "step": 0,
        "observation_mode": "normal",
        "agent": {
            "facing": facing,
            "health": health,
            "energy": energy,
            "hydration": hydration,
            "inventory": inventory or [],
            "max_inventory": 4,
            "max_inventory_weight": 10,
            "status_effects": [],
        },
        "goal": "Escape the room",
        "visible_cells": [
            {
                "relative_position": {"x": 0, "y": 0},
                "terrain": "floor",
                "entities": entities_at_origin or [],
            },
            {
                "relative_position": {"x": 1, "y": 0},
                "terrain": "floor",
                "entities": [{"id": "exit_door", "type": "door", "state": "locked"}],
            },
            {
                "relative_position": {"x": -1, "y": 0},
                "terrain": "wall",
                "entities": [],
            },
            {
                "relative_position": {"x": 0, "y": 1},
                "terrain": "floor",
                "entities": [{"id": "spark_1", "type": "hazard", "state": "active"}],
            },
        ],
        "recent_events": [],
        "allowed_action_types": ["move", "inspect", "wait", "open", "pickup", "use_item"],
    }


# ---------------------------------------------------------------------------
# 1. Observation Encoder & FrameStack Tensor Shape & Normalization Invariants
# ---------------------------------------------------------------------------


def test_observation_encoder_shapes_and_normalization():
    cfg = ObservationEncoderConfig(grid_radius=2)
    encoder = ObservationEncoder(cfg)
    assert encoder.grid_shape == (NUM_GRID_CHANNELS, 5, 5)
    assert encoder.feature_dim == NUM_SCALAR_FEATURES + NUM_GRID_CHANNELS * 25

    obs = _sample_observation(inventory=["brass_key"], entities_at_origin=[{"id": "water", "type": "item"}])
    scalars = encoder.encode_scalars(obs)
    grid = encoder.encode_grid(obs)
    vec = encoder.encode(obs)

    assert scalars.shape == (NUM_SCALAR_FEATURES,)
    assert scalars.dtype == np.float32
    assert grid.shape == (NUM_GRID_CHANNELS, 5, 5)
    assert grid.dtype == np.float32
    assert vec.shape == (encoder.feature_dim,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert float(np.min(vec)) >= 0.0 and float(np.max(vec)) <= 1.0
    # Normalized vitals & key detection
    assert pytest.approx(scalars[0], abs=1e-6) == 0.8
    assert pytest.approx(scalars[4], abs=1e-6) == 1.0  # has_key
    assert pytest.approx(scalars[8], abs=1e-6) == 1.0  # facing east one-hot
    # Grid channels: center (2, 2) has visible=1, floor=1, item=1
    assert grid[0, 2, 2] == 1.0
    assert grid[2, 2, 2] == 1.0
    assert grid[3, 2, 2] == 1.0
    # Door at (+1, 0) -> (gx=3, gy=2)
    assert grid[4, 2, 3] == 1.0
    # Hazard at (0, +1) -> (gx=2, gy=3)
    assert grid[5, 3, 2] == 1.0


def test_discrete_action_mask_respects_public_candidates():
    obs = _sample_observation(inventory=["ration"], entities_at_origin=[{"id": "key_1", "type": "item"}])
    # Without obstacle masking: all 9 slots enabled
    unmasked = discrete_action_mask(obs, mask_blocked_moves=False)
    assert unmasked.shape == (NUM_DISCRETE_ACTIONS,)
    assert unmasked.dtype == np.float32
    assert float(unmasked.sum()) == 9.0
    # With default obstacle-aware masking: west (wall at -1,0) and east (locked door at +1,0) are masked out
    masked = discrete_action_mask(obs)
    assert masked[2] == 0.0 and masked[3] == 0.0
    assert float(masked.sum()) == 7.0


def test_frame_stack_reset_push_and_bounded_memory():
    stack = FrameStack(num_frames=3)
    f0 = np.array([1.0, 2.0], dtype=np.float32)
    f1 = np.array([3.0, 4.0], dtype=np.float32)
    f2 = np.array([5.0, 6.0], dtype=np.float32)
    f3 = np.array([7.0, 8.0], dtype=np.float32)

    s0 = stack.reset(f0)
    assert s0.shape == (6,)
    assert np.allclose(s0, [1, 2, 1, 2, 1, 2])

    s1 = stack.push(f1)
    assert np.allclose(s1, [1, 2, 1, 2, 3, 4])
    stack.push(f2)
    s3 = stack.push(f3)
    assert np.allclose(s3, [3, 4, 5, 6, 7, 8])
    assert len(stack._frames) == 3


# ---------------------------------------------------------------------------
# 2. Replay Buffer Edge Cases
# ---------------------------------------------------------------------------


def test_replay_buffer_ring_overwrite_and_deterministic_sampling(tmp_path: Path):
    buf = ReplayBuffer(capacity=4, obs_dim=3, num_actions=NUM_DISCRETE_ACTIONS)
    assert len(buf) == 0
    assert not buf.is_ready(2)

    with pytest.raises(ValueError, match="cannot sample"):
        buf.sample(1, np.random.default_rng(0))

    for i in range(6):
        obs = np.full(3, float(i), dtype=np.float32)
        next_obs = np.full(3, float(i + 1), dtype=np.float32)
        buf.add(obs, i % NUM_DISCRETE_ACTIONS, float(i), next_obs, terminated=(i == 5))

    assert len(buf) == 4  # wrapped around
    assert buf.is_ready(4)
    assert buf.memory_bytes() > 0

    b1 = buf.sample(3, np.random.default_rng(123))
    b2 = buf.sample(3, np.random.default_rng(123))
    assert b1.observations.shape == (3, 3)
    assert b1.actions.shape == (3,)
    assert b1.rewards.shape == (3,)
    assert b1.terminated.shape == (3,)
    assert b1.next_action_masks.shape == (3, NUM_DISCRETE_ACTIONS)
    assert np.array_equal(b1.observations, b2.observations)
    assert np.array_equal(b1.actions, b2.actions)

    saved = buf.save(tmp_path / "replay.npz")
    assert saved.is_file()


def test_replay_buffer_rejects_nan_inf_and_bad_shapes():
    buf = ReplayBuffer(capacity=4, obs_dim=2, num_actions=3)
    good = np.array([0.5, 0.5], dtype=np.float32)
    bad_nan = np.array([np.nan, 0.0], dtype=np.float32)
    bad_inf = np.array([np.inf, 0.0], dtype=np.float32)

    with pytest.raises(ValueError, match="finite"):
        buf.add(bad_nan, 0, 1.0, good, False)
    with pytest.raises(ValueError, match="finite"):
        buf.add(good, 0, float("inf"), good, False)
    with pytest.raises(ValueError, match="finite"):
        buf.add(good, 0, 1.0, bad_inf, False)
    with pytest.raises(ValueError, match="shape"):
        buf.add(np.zeros(5, dtype=np.float32), 0, 1.0, good, False)
    with pytest.raises(ValueError, match="action"):
        buf.add(good, 99, 1.0, good, False)


# ---------------------------------------------------------------------------
# 3. Environment Reset/Step Contract & Post-Terminal Guard
# ---------------------------------------------------------------------------


def test_embodied_env_guards_stepping_after_terminal(monkeypatch):
    class FakeClient:
        def __init__(self, _url):
            self.steps = 0

        def create(self, *_args, **_kwargs):
            return {"run_id": "r1", "observation": _sample_observation()}

        def step(self, _run_id, _action):
            self.steps += 1
            return {
                "observation": _sample_observation(),
                "reward": 10,
                "done": True,
                "terminal_reason": "escaped",
                "events": [],
                "reward_breakdown": {},
                "metrics": {},
                "simulation_time": 1,
            }

        def close(self):
            pass

    monkeypatch.setattr(environment, "RustRunClient", FakeClient)
    env = EmbodiedEnv()
    env.reset(seed=1)
    assert not env.is_done
    _, _, terminated, truncated, _ = env.step(ActionRequest(type="wait"))
    assert terminated and not truncated and env.is_done

    with pytest.raises(RuntimeError, match="already done"):
        env.step(ActionRequest(type="wait"))

    # Reset clears terminal guard
    env.reset(seed=2)
    assert not env.is_done


# ---------------------------------------------------------------------------
# 4. MLPQPolicy Forward/Backward Sanity Checks & Checkpoint Resume Determinism
# ---------------------------------------------------------------------------


def test_mlp_q_forward_backward_grad_clip_and_checkpoint_resume(tmp_path: Path):
    cfg = MLPQConfig(obs_dim=8, num_actions=4, hidden_dim=16, learning_rate=1e-2, max_grad_norm=0.5)
    policy = MLPQPolicy(cfg, seed=7)

    obs = np.random.default_rng(1).standard_normal((6, 8)).astype(np.float32)
    q_vals = policy.forward(obs)
    assert q_vals.shape == (6, 4)
    assert np.all(np.isfinite(q_vals))

    buf = ReplayBuffer(capacity=16, obs_dim=8, num_actions=4)
    rng = np.random.default_rng(2)
    for _ in range(8):
        s = rng.standard_normal(8).astype(np.float32)
        ns = rng.standard_normal(8).astype(np.float32)
        buf.add(s, int(rng.integers(0, 4)), float(rng.normal(0, 5.0)), ns, bool(rng.random() < 0.2))

    batch = buf.sample(4, np.random.default_rng(3))
    stats = policy.train_step(batch)
    assert np.isfinite(stats["loss"])
    assert np.isfinite(stats["grad_norm"])
    assert stats["clipped_grad_norm"] <= cfg.max_grad_norm + 1e-5
    assert policy.optim_steps == 1

    # Save and reload full checkpoint (weights + target + Adam + RNG)
    ckpt = policy.save(tmp_path / "mlp_ckpt.json")
    restored = MLPQPolicy.load(ckpt)
    for key in policy.params:
        assert np.allclose(policy.params[key], restored.params[key])
        assert np.allclose(policy.target_params[key], restored.target_params[key])
        assert np.allclose(policy.adam_m[key], restored.adam_m[key])
        assert np.allclose(policy.adam_v[key], restored.adam_v[key])

    # Subsequent training step on identical batch produces identical parameters
    batch2 = buf.sample(4, np.random.default_rng(9))
    stats_a = policy.train_step(batch2)
    stats_b = restored.train_step(batch2)
    assert pytest.approx(stats_a["loss"], abs=1e-7) == stats_b["loss"]
    for key in policy.params:
        assert np.allclose(policy.params[key], restored.params[key], atol=1e-7)


def test_tabular_q_checkpoint_restores_rng_state(tmp_path: Path):
    policy = TabularQPolicy(TabularQConfig(epsilon=0.5), seed=42)
    obs = _sample_observation()
    _ = policy.act(obs)
    ckpt = policy.save(tmp_path / "tabular.json")
    restored = TabularQPolicy.load(ckpt, seed=999)
    # Restored RNG stream matches original exactly regardless of fallback seed
    seq_a = [policy.act(obs).model_dump(exclude_none=True) for _ in range(10)]
    seq_b = [restored.act(obs).model_dump(exclude_none=True) for _ in range(10)]
    assert seq_a == seq_b


# ---------------------------------------------------------------------------
# 5. Experiment Config Loading, CLI Overrides & Snapshotting
# ---------------------------------------------------------------------------


def test_experiment_config_overrides_and_snapshot(tmp_path: Path):
    cfg_path = tmp_path / "exp.json"
    cfg_path.write_text(json.dumps({"experiment_name": "test-exp", "algorithm": "mlp_q", "episodes": 4}), encoding="utf-8")
    cfg = load_training_config(cfg_path, overrides=["episodes=12", "learning_rate=0.005", "reward_clip=2.0"])
    assert isinstance(cfg, TrainingExperimentConfig)
    assert cfg.episodes == 12
    assert cfg.learning_rate == 0.005
    assert cfg.reward_clip == 2.0

    snap = snapshot_training_config(cfg, tmp_path / "run_out")
    snap_data = json.loads(snap.read_text(encoding="utf-8"))
    assert snap_data["fingerprint"] == cfg.fingerprint()
    assert snap_data["episodes"] == 12


# ---------------------------------------------------------------------------
# 6. 2-Step Training + Deterministic Evaluation Smoke Test (CPU)
# ---------------------------------------------------------------------------


class _TwoStepMockEnv:
    """Fast deterministic 2-step environment following EmbodiedEnv semantics."""

    def __init__(self) -> None:
        self._step = 0
        self._seed = 0

    def __enter__(self) -> _TwoStepMockEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step = 0
        self._seed = seed
        return _sample_observation(health=100), {"run_id": f"mock-{seed}", "seed": seed}

    def step(self, action: ActionRequest | dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 2
        escaped = done and (self._seed % 2 == 0)
        terminated = done and escaped
        truncated = done and not escaped
        reason = "escaped" if escaped else ("timeout" if done else None)
        reward = 10.0 if escaped else -1.0
        return (
            _sample_observation(health=100 - self._step * 5),
            reward,
            terminated,
            truncated,
            {
                "run_id": f"mock-{self._seed}",
                "action_valid": True,
                "terminal_reason": reason,
                "events": [],
                "evaluator": {
                    "metrics": {
                        "invalid_actions": 0,
                        "exploration_coverage": 0.5,
                        "resource_efficiency": 0.9,
                    }
                },
            },
        )


def test_two_step_mlp_training_and_deterministic_evaluation_smoke(tmp_path: Path):
    encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    num_frames = 2
    policy = MLPQPolicy(
        MLPQConfig(
            obs_dim=encoder.feature_dim * num_frames,
            hidden_dim=16,
            learning_rate=1e-3,
            epsilon_start=0.2,
            epsilon_end=0.05,
            epsilon_decay_steps=10,
        ),
        seed=0,
    )

    train_eps, train_stats = train_mlp_q(
        _TwoStepMockEnv,
        policy,
        seeds=[0, 1, 2],
        encoder=encoder,
        num_frames=num_frames,
        replay_capacity=32,
        batch_size=2,
        warmup_steps=2,
        max_steps=4,
        reward_scale=0.1,
        reward_clip=1.0,
    )
    assert len(train_eps) == 3
    assert train_stats["env_steps"] == 6.0
    assert train_stats["optim_steps"] >= 1.0
    assert np.isfinite(train_stats["mean_loss"])

    traj_path = tmp_path / "eval_rollouts.jsonl"
    eval_report = evaluate_policy(
        _TwoStepMockEnv,
        policy,
        seeds=[10, 11],
        max_steps=4,
        encoder=encoder,
        num_frames=num_frames,
        export_trajectories_path=traj_path,
    )
    assert eval_report["policy"] == "mlp_q"
    assert eval_report["episodes"] == 2
    assert eval_report["success_rate"] == 0.5  # seed 10 escapes, seed 11 times out
    assert eval_report["mean_episode_length"] == 2.0
    assert eval_report["mean_inference_latency_ms"] >= 0.0
    assert eval_report["inference_hz"] is not None and eval_report["inference_hz"] > 0.0
    assert traj_path.is_file()
    exported_lines = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(exported_lines) == 4  # 2 episodes x 2 steps


def test_two_step_tabular_training_and_evaluation_smoke():
    policy = TabularQPolicy(TabularQConfig(learning_rate=0.5, discount=0.9, epsilon=0.1), seed=0)
    train_eps = train_tabular_q(_TwoStepMockEnv, policy, seeds=[0, 1], max_steps=4)
    assert len(train_eps) == 2
    assert policy.total_updates == 4

    report = evaluate_policy(_TwoStepMockEnv, policy, seeds=[2, 3], max_steps=4)
    assert report["policy"] == "tabular_q"
    assert report["episodes"] == 2
    assert report["success_rate"] == 0.5
    assert report["mean_episode_length"] == 2.0


def test_encoded_env_wrapper_reward_scaling_and_clipping():
    with EncodedEnvWrapper(_TwoStepMockEnv(), num_frames=2, reward_scale=0.5, reward_clip=1.0) as env:
        _, reset_info = env.reset(seed=0)
        assert reset_info["encoded_observation"].shape == (env.observation_dim,)
        assert reset_info["action_mask"].shape == (NUM_DISCRETE_ACTIONS,)
        _, r1, _, _, info1 = env.step(ActionRequest(type="wait"))
        assert r1 == -0.5 and info1["raw_reward"] == -1.0
        _, r2, term2, _, info2 = env.step(ActionRequest(type="wait"))
        assert term2 and r2 == 1.0 and info2["raw_reward"] == 10.0  # 10 * 0.5 = 5 -> clipped to 1.0
