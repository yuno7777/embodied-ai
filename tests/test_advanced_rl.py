"""CPU unit & smoke tests for Egocentric SLAM memory, PER, Double/Dueling DQN, and Masked-Action PPO."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from embodied_ai.dqn import DuelingDQNConfig, DuelingDQNPolicy, train_dueling_dqn
from embodied_ai.evaluator import evaluate_policy
from embodied_ai.experiment_config import load_training_config
from embodied_ai.observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    EncodedEnvWrapper,
    ObservationEncoder,
    ObservationEncoderConfig,
)
from embodied_ai.ppo import MaskedPPOConfig, MaskedPPOPolicy, RolloutBuffer, train_masked_ppo
from embodied_ai.replay_buffer import PrioritizedReplayBuffer
from embodied_ai.schemas import ActionRequest
from embodied_ai.slam_memory import (
    SLAM_GRID_CHANNELS,
    SLAM_SCALAR_FEATURES,
    EgocentricSLAMConfig,
    EgocentricSLAMMemory,
)


def _obs(
    *,
    health: int = 90,
    visible_cells: list[dict[str, Any]] | None = None,
    recent_events: list[str] | None = None,
    allowed: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "adv-test",
        "step": 0,
        "observation_mode": "normal",
        "agent": {
            "facing": "east",
            "health": health,
            "energy": 80,
            "hydration": 80,
            "inventory": [],
            "max_inventory": 4,
            "max_inventory_weight": 10,
            "status_effects": [],
        },
        "goal": "Escape",
        "visible_cells": visible_cells
        if visible_cells is not None
        else [
            {"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": []},
            {"relative_position": {"x": 1, "y": 0}, "terrain": "floor", "entities": [{"id": "k1", "type": "item"}]},
        ],
        "recent_events": recent_events or [],
        "allowed_action_types": allowed or ["move", "inspect", "wait"],
    }


# ---------------------------------------------------------------------------
# 1. Egocentric SLAM Memory
# ---------------------------------------------------------------------------


def test_slam_memory_odometry_persistence_and_blocked_moves():
    slam = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=3))
    assert slam.grid_shape == (SLAM_GRID_CHANNELS, 7, 7)
    assert slam.feature_dim == SLAM_SCALAR_FEATURES + SLAM_GRID_CHANNELS * 49

    # Initial observation at (0, 0) sees item at (+1, 0)
    slam.reset(_obs())
    assert slam.pose == (0, 0)
    assert slam.explored_cells == 2

    # Blocked move north -> pose must NOT change
    slam.update(
        ActionRequest(type="move", direction="north"),
        _obs(recent_events=["Movement blocked."]),
    )
    assert slam.pose == (0, 0)

    # Successful move west -> pose shifts to (-1, 0); remembered item at (1, 0) is now at relative (+2, 0)
    slam.update(
        ActionRequest(type="move", direction="west"),
        _obs(
            visible_cells=[{"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": []}],
            recent_events=["Movement completed."],
        ),
    )
    assert slam.pose == (-1, 0)
    grid = slam.encode_memory_grid()
    # Center is (3, 3); relative (+2, 0) -> gx=5, gy=3
    assert grid[0, 3, 5] == 1.0  # still explored
    assert grid[3, 3, 5] == 1.0  # still remembers item even though not in current visible_cells!
    vec = slam.encode()
    assert vec.shape == (slam.feature_dim,)
    assert np.all(np.isfinite(vec))


# ---------------------------------------------------------------------------
# 2. Prioritized Experience Replay
# ---------------------------------------------------------------------------


def test_prioritized_replay_buffer_weights_and_priority_updates():
    buf = PrioritizedReplayBuffer(capacity=8, obs_dim=4, num_actions=3, alpha=0.6, beta_start=0.4, beta_end=1.0)
    rng = np.random.default_rng(0)
    for i in range(6):
        s = np.full(4, float(i), dtype=np.float32)
        buf.add(s, i % 3, float(i), s + 1.0, terminated=False)

    batch = buf.sample(4, rng)
    assert batch.indices.shape == (4,)
    assert batch.weights.shape == (4,)
    assert np.all(np.isfinite(batch.weights))
    assert float(np.max(batch.weights)) == pytest.approx(1.0, abs=1e-6)

    # Strongly boost priority of index 0 and verify it is sampled more often
    buf.update_priorities(np.array([0, 1]), np.array([100.0, 0.01]))
    hits = 0
    for _ in range(40):
        b = buf.sample(1, rng)
        if int(b.indices[0]) == 0:
            hits += 1
    assert hits > 20

    with pytest.raises(ValueError, match="finite"):
        buf.update_priorities(np.array([0]), np.array([np.nan]))


# ---------------------------------------------------------------------------
# 3. Double / Dueling DQN
# ---------------------------------------------------------------------------


def test_dueling_dqn_decomposition_grad_clip_and_checkpoint_resume(tmp_path: Path):
    cfg = DuelingDQNConfig(obs_dim=8, num_actions=4, hidden_dim=16, learning_rate=5e-3, max_grad_norm=0.5)
    policy = DuelingDQNPolicy(cfg, seed=11)

    x = np.random.default_rng(1).standard_normal((5, 8)).astype(np.float32)
    _, _, vals, _advs, q_vals = policy._forward_components(x)
    assert q_vals.shape == (5, 4)
    # Dueling invariant: mean_a Q(s, a) == V(s)
    assert np.allclose(np.mean(q_vals, axis=1, keepdims=True), vals, atol=1e-5)

    buf = PrioritizedReplayBuffer(capacity=16, obs_dim=8, num_actions=4)
    rng = np.random.default_rng(2)
    for _ in range(8):
        s = rng.standard_normal(8).astype(np.float32)
        ns = rng.standard_normal(8).astype(np.float32)
        buf.add(s, int(rng.integers(0, 4)), float(rng.normal(0, 3.0)), ns, bool(rng.random() < 0.2))

    batch = buf.sample(4, np.random.default_rng(3))
    stats, td_err = policy.train_step(batch)
    assert np.isfinite(stats["loss"])
    assert stats["clipped_grad_norm"] <= cfg.max_grad_norm + 1e-5
    assert td_err.shape == (4,) and np.all(np.isfinite(td_err))

    ckpt = policy.save(tmp_path / "dqn.json")
    restored = DuelingDQNPolicy.load(ckpt)
    b2 = buf.sample(4, np.random.default_rng(4))
    s_a, e_a = policy.train_step(b2)
    s_b, e_b = restored.train_step(b2)
    assert pytest.approx(s_a["loss"], abs=1e-7) == s_b["loss"]
    assert np.allclose(e_a, e_b, atol=1e-7)


# ---------------------------------------------------------------------------
# 4. Masked-Action PPO & GAE(lambda)
# ---------------------------------------------------------------------------


def test_masked_ppo_zero_prob_on_invalid_actions_and_gae_truncation():
    # Action masking invariant: invalid actions must get exactly 0.0 probability
    logits = np.array([[5.0, 10.0, -2.0, 100.0]], dtype=np.float32)
    mask = np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    probs, log_probs, entropy = MaskedPPOPolicy.masked_probs_and_log_probs(logits, mask)
    assert probs[0, 1] == 0.0 and probs[0, 3] == 0.0
    assert pytest.approx(float(np.sum(probs)), abs=1e-6) == 1.0
    assert np.all(np.isfinite(log_probs)) and float(entropy[0]) >= 0.0

    # GAE(lambda) invariant: truncated step preserves value bootstrap; terminated zeroes it
    rb = RolloutBuffer(capacity=2, obs_dim=2, num_actions=2)
    rb.add(np.zeros(2, np.float32), 0, np.ones(2, np.float32), -0.5, 1.0, 2.0, terminated=False, truncated=True)
    rb.add(np.zeros(2, np.float32), 0, np.ones(2, np.float32), -0.5, 3.0, 4.0, terminated=True, truncated=False)
    rb.compute_returns_and_advantages(last_value=10.0, last_terminated=True, discount=0.5, gae_lambda=0.9)
    # Step 1 (terminated=True): delta = 3 + 0 - 4 = -1, return = 3
    assert pytest.approx(float(rb.advantages[1]), abs=1e-6) == -1.0
    assert pytest.approx(float(rb.returns[1]), abs=1e-6) == 3.0
    # Step 0 (truncated=True, not terminated): bootstraps values[1]=4.0 -> delta = 1 + 0.5*4 - 2 = 1.0, trace cut
    assert pytest.approx(float(rb.advantages[0]), abs=1e-6) == 1.0
    assert pytest.approx(float(rb.returns[0]), abs=1e-6) == 3.0


def test_masked_ppo_update_and_checkpoint_resume(tmp_path: Path):
    cfg = MaskedPPOConfig(obs_dim=6, num_actions=4, hidden_dim=16, rollout_steps=8, update_epochs=2, minibatch_size=4)
    policy = MaskedPPOPolicy(cfg, seed=5)
    rb = RolloutBuffer(capacity=8, obs_dim=6, num_actions=4)
    rng = np.random.default_rng(7)
    for t in range(8):
        s = rng.standard_normal(6).astype(np.float32)
        m = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32)
        _, logits, vals = policy.forward(s)
        _, log_p, _ = policy.masked_probs_and_log_probs(logits, m[None, :])
        rb.add(s, 0, m, float(log_p[0, 0]), float(rng.normal()), float(vals[0]), terminated=(t == 7), truncated=False)
    rb.compute_returns_and_advantages(0.0, True, discount=cfg.discount, gae_lambda=cfg.gae_lambda)

    ckpt = policy.save(tmp_path / "ppo.json")
    restored = MaskedPPOPolicy.load(ckpt)

    stats_a = policy.update(rb)
    stats_b = restored.update(rb)
    assert all(np.isfinite(v) for v in stats_a.values())
    assert pytest.approx(stats_a["policy_loss"], abs=1e-6) == stats_b["policy_loss"]
    for key in policy.params:
        assert np.allclose(policy.params[key], restored.params[key], atol=1e-6)


# ---------------------------------------------------------------------------
# 5. End-to-End CPU Smoke Tests (SLAM + DQN & SLAM + PPO) + Configs
# ---------------------------------------------------------------------------


class _MiniEnv:
    def __init__(self) -> None:
        self._step = 0
        self._seed = 0

    def __enter__(self) -> _MiniEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step = 0
        self._seed = seed
        return _obs(), {"run_id": f"m-{seed}", "seed": seed}

    def step(self, action: ActionRequest | dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 3
        escaped = done and (self._seed % 2 == 0)
        return (
            _obs(recent_events=["Movement completed."]),
            10.0 if escaped else -1.0,
            done and escaped,
            done and not escaped,
            {
                "run_id": f"m-{self._seed}",
                "action_valid": True,
                "terminal_reason": "escaped" if escaped else ("timeout" if done else None),
                "events": [],
                "evaluator": {"metrics": {"invalid_actions": 0, "exploration_coverage": 0.4, "resource_efficiency": 0.8}},
            },
        )


def test_slam_dqn_and_slam_ppo_train_eval_smoke():
    encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    probe = EncodedEnvWrapper(_MiniEnv(), encoder=encoder, num_frames=1, use_slam_memory=True, slam_radius=3)
    obs_dim = probe.observation_dim
    probe.close()

    dqn = DuelingDQNPolicy(DuelingDQNConfig(obs_dim=obs_dim, hidden_dim=16, num_actions=NUM_DISCRETE_ACTIONS), seed=0)
    dqn_eps, dqn_stats = train_dueling_dqn(
        _MiniEnv,
        dqn,
        seeds=[0, 1],
        encoder=encoder,
        use_slam_memory=True,
        slam_radius=3,
        replay_capacity=32,
        batch_size=2,
        warmup_steps=2,
        max_steps=4,
    )
    assert len(dqn_eps) == 2 and dqn_stats["optim_steps"] >= 1.0
    dqn_eval = evaluate_policy(_MiniEnv, dqn, seeds=[2, 3], max_steps=4, encoder=encoder, use_slam_memory=True, slam_radius=3)
    assert dqn_eval["policy"] == "dueling_dqn" and dqn_eval["success_rate"] == 0.5

    ppo = MaskedPPOPolicy(MaskedPPOConfig(obs_dim=obs_dim, hidden_dim=16, rollout_steps=4, update_epochs=2, minibatch_size=2), seed=0)
    ppo_eps, ppo_stats = train_masked_ppo(
        _MiniEnv,
        ppo,
        seeds=[0, 1],
        encoder=encoder,
        use_slam_memory=True,
        slam_radius=3,
        max_steps=4,
    )
    assert len(ppo_eps) == 2 and ppo_stats["updates"] >= 1.0
    ppo_eval = evaluate_policy(_MiniEnv, ppo, seeds=[2, 3], max_steps=4, encoder=encoder, use_slam_memory=True, slam_radius=3)
    assert ppo_eval["policy"] == "masked_ppo" and ppo_eval["success_rate"] == 0.5


def test_checked_in_dqn_and_ppo_configs_validate():
    dqn_cfg = load_training_config(Path("configs/experiments/dueling-dqn-v1.json"))
    ppo_cfg = load_training_config(Path("configs/experiments/masked-ppo-v1.json"))
    assert dqn_cfg.algorithm == "dueling_dqn" and dqn_cfg.use_slam_memory is True
    assert ppo_cfg.algorithm == "masked_ppo" and ppo_cfg.use_slam_memory is True
