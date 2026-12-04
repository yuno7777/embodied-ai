"""Comprehensive unit tests for V2.2 wave features (NoisyNet, n-step, intrinsic bonus, DT, LLM subgoals, schema parity)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from embodied_ai.dqn import DuelingDQNConfig, DuelingDQNPolicy, train_dueling_dqn
from embodied_ai.experiment_config import load_training_config
from embodied_ai.hierarchical import HierarchicalController, LLMSubgoalManager, Subgoal
from embodied_ai.observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    ObservationEncoder,
    ObservationEncoderConfig,
    discrete_action_mask,
)
from embodied_ai.offline_rl import DecisionTransformerPolicy, train_decision_transformer
from embodied_ai.ppo import MaskedPPOConfig, MaskedPPOPolicy, train_masked_ppo
from embodied_ai.schemas import WorldGeneratorConfig
from embodied_ai.slam_memory import EgocentricSLAMConfig, EgocentricSLAMMemory
from embodied_ai.torch_policies import train_cnn_gru_ppo


def _make_obs(
    step: int = 0,
    *,
    health: int = 100,
    energy: int = 95,
    hydration: int = 90,
    inventory: list[str] | None = None,
    entities: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "v22-test-run",
        "step": step,
        "observation_mode": "normal",
        "agent": {
            "facing": "east",
            "health": health,
            "energy": energy,
            "hydration": hydration,
            "inventory": list(inventory or []),
            "max_inventory": 4,
            "max_inventory_weight": 8,
            "status_effects": [],
        },
        "goal": "Find the service key, unlock the service door, retrieve the exit key, and leave.",
        "visible_cells": [
            {"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": list(entities or [])},
            {"relative_position": {"x": 1, "y": 0}, "terrain": "floor", "entities": []},
            {"relative_position": {"x": 0, "y": 1}, "terrain": "floor", "entities": []},
            {"relative_position": {"x": -1, "y": 0}, "terrain": "wall", "entities": []},
        ],
        "recent_events": [],
        "perception_note": None,
        "allowed_action_types": ["move", "inspect", "pickup", "drop", "use_item", "open", "close", "talk", "give", "wait", "rest"],
    }


class _MiniEnv:
    """Fast deterministic in-memory environment for V2.2 trainer smoke checks."""

    def __init__(self, horizon: int = 6) -> None:
        self.horizon = horizon
        self.step_count = 0

    def __enter__(self) -> _MiniEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def close(self) -> None:
        return None

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        _ = (seed, options)
        self.step_count = 0
        return _make_obs(0), {"run_id": f"mini-{seed}", "step_number": 0}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        _ = action
        self.step_count += 1
        terminated = self.step_count >= self.horizon
        reward = 5.0 if terminated else -1.0
        obs = _make_obs(self.step_count, energy=max(10, 95 - self.step_count * 2))
        info = {
            "run_id": "mini",
            "step_number": self.step_count,
            "terminal_reason": "escaped" if terminated else None,
            "metrics": {"invalid_actions": 0},
        }
        return obs, reward, terminated, False, info


def test_observation_encoder_scratch_buffers_return_independent_copies() -> None:
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    v1 = enc.encode(_make_obs(0, health=100, energy=90))
    v2 = enc.encode(_make_obs(1, health=40, energy=20, inventory=["exit_key"]))
    assert v1.shape == (enc.feature_dim,)
    assert v2.shape == (enc.feature_dim,)
    assert not np.allclose(v1, v2)
    assert np.isclose(v1[0], 1.0)
    assert np.isclose(v2[0], 0.4)


def test_noisy_dueling_dqn_noise_updates_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    obs = _make_obs(0)
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    x = enc.encode(obs)
    mask = discrete_action_mask(obs)

    policy = DuelingDQNPolicy(
        DuelingDQNConfig(obs_dim=enc.feature_dim, hidden_dim=16, noisy_net=True, noisy_sigma_init=0.4),
        seed=11,
    )
    assert "w_adv_sigma" in policy.params and "b_adv_sigma" in policy.params

    # Greedy forward uses zero noise (deterministic across reset_noise calls)
    q_det_a = policy.forward(x, noisy=False).copy()
    policy.reset_noise()
    q_det_b = policy.forward(x, noisy=False).copy()
    np.testing.assert_allclose(q_det_a, q_det_b)

    # Exploratory forward uses fresh factorized Gaussian noise after reset_noise()
    q_noisy_a = policy.forward(x, noisy=True).copy()
    policy.reset_noise()
    q_noisy_b = policy.forward(x, noisy=True).copy()
    assert not np.allclose(q_noisy_a, q_noisy_b)

    # Checkpoint round-trip preserves sigma weights and exact deterministic Q-values
    ckpt = tmp_path / "noisy_dqn.json"
    policy.save(ckpt)
    loaded = DuelingDQNPolicy.load(ckpt)
    assert loaded.config.noisy_net is True
    np.testing.assert_allclose(loaded.params["w_adv_sigma"], policy.params["w_adv_sigma"])
    np.testing.assert_allclose(loaded.forward(x, noisy=False), q_det_a)
    act_idx, req = loaded.act_encoded(obs, x, mask, greedy=True)
    assert 0 <= act_idx < NUM_DISCRETE_ACTIONS
    assert req.type in obs["allowed_action_types"]


def test_train_dueling_dqn_with_n_step_and_intrinsic_reward() -> None:
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    slam_dim = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=4)).feature_dim
    policy = DuelingDQNPolicy(
        DuelingDQNConfig(obs_dim=enc.feature_dim + slam_dim, hidden_dim=16, noisy_net=True),
        seed=5,
    )
    before_sigma = policy.params["w_adv_sigma"].copy()
    episodes, stats = train_dueling_dqn(
        lambda: _MiniEnv(horizon=6),
        policy,
        seeds=[1, 2, 3],
        encoder=enc,
        use_slam_memory=True,
        slam_radius=4,
        batch_size=4,
        warmup_steps=4,
        max_steps=8,
        n_step=3,
        intrinsic_reward_coef=0.25,
    )
    assert len(episodes) == 3
    assert stats["optim_steps"] > 0
    assert np.isfinite(stats["mean_loss"])
    # Gradient must flow into noisy sigma parameters
    assert not np.allclose(before_sigma, policy.params["w_adv_sigma"])


def test_train_masked_ppo_with_intrinsic_reward() -> None:
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    slam_dim = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=4)).feature_dim
    policy = MaskedPPOPolicy(
        MaskedPPOConfig(
            obs_dim=enc.feature_dim + slam_dim,
            hidden_dim=16,
            rollout_steps=8,
            update_epochs=2,
            minibatch_size=4,
        ),
        seed=7,
    )
    episodes, stats = train_masked_ppo(
        lambda: _MiniEnv(horizon=5),
        policy,
        seeds=[1, 2],
        encoder=enc,
        use_slam_memory=True,
        slam_radius=4,
        max_steps=8,
        intrinsic_reward_coef=0.2,
    )
    assert len(episodes) == 2
    assert stats["updates"] >= 1
    assert np.isfinite(stats["mean_policy_loss"])


def test_decision_transformer_causal_rtg_training_and_roundtrip(tmp_path: Path) -> None:
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    records: list[dict[str, Any]] = []
    for run_idx in range(2):
        for step in range(4):
            o = _make_obs(step, energy=100 - step * 3)
            nxt = _make_obs(step + 1, energy=97 - step * 3)
            records.append(
                {
                    "run_id": f"dt-run-{run_idx}",
                    "step": step + 1,
                    "observation": o,
                    "chosen_action": {"type": "move", "direction": "east"},
                    "reward": 10.0 if step == 3 else -1.0,
                    "next_observation": nxt,
                    "done": step == 3,
                    "terminal_reason": "escaped" if step == 3 else None,
                }
            )
    policy, stats = train_decision_transformer(
        records,
        encoder=enc,
        context_len=3,
        embed_dim=16,
        epochs=6,
        batch_size=4,
        seed=3,
    )
    assert stats["sequences"] == 8.0
    assert stats["optim_steps"] > 0
    assert np.isfinite(stats["final_loss"])

    obs = _make_obs(0)
    x = enc.encode(obs)
    mask = discrete_action_mask(obs)
    policy.reset_context()
    idx, req = policy.act_with_rtg(obs, x, mask, target_return=50.0)
    assert 0 <= idx < NUM_DISCRETE_ACTIONS
    assert req.type in obs["allowed_action_types"]

    ckpt = tmp_path / "dt.json"
    policy.save(ckpt)
    loaded = DecisionTransformerPolicy.load(ckpt)
    loaded.reset_context()
    idx2, _ = loaded.act_with_rtg(obs, x, mask, target_return=50.0)
    assert idx2 == idx


def test_llm_subgoal_manager_budget_and_fallback() -> None:
    obs = _make_obs(0)
    calls = 0

    def fake_llm(_obs: dict[str, Any]) -> tuple[str, int]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return "Subgoal: acquire_key", 120
        return "unparseable gibberish", 80

    manager = LLMSubgoalManager(fake_llm, max_calls=2, max_tokens=150)
    assert manager(obs) == Subgoal.ACQUIRE_KEY
    assert manager.calls_used == 1
    assert manager.tokens_used == 120
    # Second call parses badly -> falls back cleanly
    g2 = manager(obs)
    assert isinstance(g2, Subgoal)
    assert manager.calls_used == 2
    assert manager.fallback_count == 1
    # Third call exceeds budget -> skips LLM and falls back directly
    g3 = manager(obs)
    assert isinstance(g3, Subgoal)
    assert manager.calls_used == 2
    assert manager.fallback_count == 2

    class _WaitWorker:
        def act(self, _obs: dict[str, Any]) -> Any:
            from embodied_ai.schemas import ActionRequest
            return ActionRequest(type="wait")

    controller = HierarchicalController(
        _WaitWorker(),
        manager_fn=LLMSubgoalManager(lambda _o: ("unlock_exit", 10), max_calls=5),
    )
    decision = controller.decide(obs)
    assert decision.action.type in obs["allowed_action_types"]
    assert decision.agent_metadata is not None and decision.agent_metadata.planner is not None
    assert "unlock_exit" in decision.decision_summary


def test_train_cnn_gru_ppo_requires_optional_torch_extra() -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        with pytest.raises(RuntimeError, match="PyTorch is required"):
            train_cnn_gru_ppo(lambda: _MiniEnv(), bundle=object(), seeds=[1])
    else:
        assert torch is not None


def test_multi_key_chain_generator_config_validates_against_schema() -> None:
    cfg_path = Path(__file__).parents[1] / "configs" / "generator" / "multi-key-chain-v1.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    validated = WorldGeneratorConfig.model_validate(raw)
    assert validated.multi_key_chain is True
    assert validated.min_rooms == 3 and validated.max_rooms == 4


def test_experiment_config_v22_fields_and_cli_overrides() -> None:
    updated = load_training_config(
        None,
        overrides=["experiment_name=v22-check", "algorithm=dueling_dqn", "noisy_net=true", "n_step=3", "intrinsic_reward_coef=0.15"],
    )
    assert updated.noisy_net is True
    assert updated.n_step == 3
    assert np.isclose(updated.intrinsic_reward_coef, 0.15)
