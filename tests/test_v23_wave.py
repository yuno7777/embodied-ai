"""Comprehensive unit tests for V2.3 wave features (vectorized n-step/intrinsic, DT/MPC/Hierarchical CLI, SQLite index)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from embodied_ai import cli
from embodied_ai.dqn import DuelingDQNConfig, DuelingDQNPolicy, train_dueling_dqn_vec
from embodied_ai.evaluator import evaluate_policy
from embodied_ai.experiments import ExperimentManifest
from embodied_ai.observation_encoder import ObservationEncoder, ObservationEncoderConfig
from embodied_ai.offline_rl import train_decision_transformer
from embodied_ai.ppo import MaskedPPOConfig, MaskedPPOPolicy, train_masked_ppo_vec
from embodied_ai.registry import ExperimentIndexDB
from embodied_ai.slam_memory import EgocentricSLAMConfig, EgocentricSLAMMemory
from embodied_ai.torch_policies import load_cnn_gru_ppo


def _obs(step: int = 0, *, energy: int = 95) -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "v23-run",
        "step": step,
        "observation_mode": "normal",
        "agent": {
            "facing": "east",
            "health": 100,
            "energy": energy,
            "hydration": 90,
            "inventory": [],
            "max_inventory": 4,
            "max_inventory_weight": 8,
            "status_effects": [],
        },
        "goal": "Find keys and exit.",
        "visible_cells": [
            {"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": []},
            {"relative_position": {"x": 1, "y": 0}, "terrain": "floor", "entities": []},
            {"relative_position": {"x": 0, "y": 1}, "terrain": "floor", "entities": []},
        ],
        "recent_events": [],
        "perception_note": None,
        "allowed_action_types": ["move", "inspect", "pickup", "drop", "use_item", "open", "close", "talk", "give", "wait", "rest"],
    }


class _MiniVecEnv:
    def __init__(self, horizon: int = 5) -> None:
        self.horizon = horizon
        self.t = 0

    def __enter__(self) -> _MiniVecEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def close(self) -> None:
        return None

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        _ = (seed, options)
        self.t = 0
        return _obs(0), {"run_id": f"v23-{seed}", "step_number": 0}

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        _ = action
        self.t += 1
        done = self.t >= self.horizon
        return (
            _obs(self.t, energy=max(10, 95 - self.t * 2)),
            5.0 if done else -1.0,
            done,
            False,
            {"run_id": "v23", "step_number": self.t, "terminal_reason": "escaped" if done else None, "action_valid": True},
        )


def test_train_dueling_dqn_vec_with_n_step_noisy_and_intrinsic_reward() -> None:
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    slam_dim = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=4)).feature_dim
    policy = DuelingDQNPolicy(
        DuelingDQNConfig(obs_dim=enc.feature_dim + slam_dim, hidden_dim=16, noisy_net=True),
        seed=4,
    )
    sigma_before = policy.params["w_adv_sigma"].copy()
    stats = train_dueling_dqn_vec(
        lambda: _MiniVecEnv(horizon=5),
        policy,
        num_envs=2,
        total_env_steps=20,
        encoder=enc,
        use_slam_memory=True,
        slam_radius=4,
        batch_size=4,
        warmup_steps=6,
        n_step=3,
        intrinsic_reward_coef=0.2,
    )
    assert stats["env_steps"] == 20.0
    assert stats["optim_steps"] > 0
    assert stats["completed_episodes"] >= 2
    assert np.isfinite(stats["mean_loss"])
    assert not np.allclose(sigma_before, policy.params["w_adv_sigma"])


def test_train_masked_ppo_vec_with_intrinsic_reward() -> None:
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    slam_dim = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=4)).feature_dim
    policy = MaskedPPOPolicy(
        MaskedPPOConfig(obs_dim=enc.feature_dim + slam_dim, hidden_dim=16, rollout_steps=8, update_epochs=2, minibatch_size=4),
        seed=9,
    )
    stats = train_masked_ppo_vec(
        lambda: _MiniVecEnv(horizon=5),
        policy,
        num_envs=2,
        total_env_steps=16,
        encoder=enc,
        use_slam_memory=True,
        slam_radius=4,
        intrinsic_reward_coef=0.15,
    )
    assert stats["env_steps"] == 16.0
    assert stats["updates"] >= 2
    assert np.isfinite(stats["mean_policy_loss"])


def test_evaluate_policy_decision_transformer_rtg_countdown() -> None:
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    records = [
        {
            "run_id": "r1",
            "step": s + 1,
            "observation": _obs(s, energy=100 - s * 2),
            "chosen_action": {"type": "move", "direction": "east"},
            "reward": 10.0 if s == 3 else -1.0,
            "next_observation": _obs(s + 1, energy=98 - s * 2),
            "done": s == 3,
            "terminal_reason": "escaped" if s == 3 else None,
        }
        for s in range(4)
    ]
    dt_policy, _ = train_decision_transformer(records, encoder=enc, context_len=3, embed_dim=16, epochs=4, batch_size=4, seed=2)
    report = evaluate_policy(
        lambda: _MiniVecEnv(horizon=4),
        dt_policy,
        seeds=[0, 1],
        max_steps=6,
        encoder=enc,
        target_return=25.0,
    )
    assert report["episodes"] == 2
    assert report["success_rate"] == 1.0
    assert report["inference_hz"] > 0.0


def test_cli_provider_for_hierarchical_and_mpc() -> None:
    obs = _obs(0)
    hier = cli.provider_for("hierarchical", seed=7)
    act_h = hier.act(obs)
    assert act_h.type in obs["allowed_action_types"]

    mpc = cli.provider_for("mpc", seed=7)
    act_m = mpc.act(obs)
    assert act_m.type in obs["allowed_action_types"]


def test_cli_train_dt_subcommand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    traj = tmp_path / "traj.jsonl"
    rows = [
        {
            "run_id": "dt-cli-1",
            "step": s + 1,
            "observation": _obs(s),
            "chosen_action": {"type": "move", "direction": "east"},
            "reward": 5.0 if s == 2 else -1.0,
            "next_observation": _obs(s + 1),
            "done": s == 2,
            "terminal_reason": "escaped" if s == 2 else None,
        }
        for s in range(3)
    ]
    traj.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ckpt = tmp_path / "dt_ckpt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["embodied-ai", "train-dt", "--trajectory", str(traj), "--checkpoint", str(ckpt), "--context-len", "2", "--embed-dim", "16", "--epochs", "3"],
    )
    cli.main()
    out = json.loads(capsys.readouterr().out)
    assert out["policy"] == "decision_transformer"
    assert ckpt.exists()


def test_load_cnn_gru_ppo_requires_optional_torch_extra(tmp_path: Path) -> None:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        with pytest.raises(RuntimeError, match="PyTorch is required"):
            load_cnn_gru_ppo(tmp_path / "missing.pt")
    else:
        assert torch is not None


def test_sqlite_experiment_index_db_upserts_and_queries(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    m1 = ExperimentManifest(
        scenario_id="survival_room", seed=1, provider="scripted", observation_mode="normal", memory_mode="none", memory_window=1
    )
    m2 = ExperimentManifest(
        scenario_id="procedural", seed=2, provider="dueling_dqn", observation_mode="directional_fov", memory_mode="none", memory_window=1
    )
    m1.persist(root / "run1")
    m2.persist(root / "run2")
    study_dir = root / "studies" / "dqn"
    study_dir.mkdir(parents=True, exist_ok=True)
    (study_dir / "study_report.json").write_text(
        json.dumps(
            {
                "experiment_name": "dqn-v23",
                "algorithm": "dueling_dqn",
                "observation_mode": "normal",
                "config_fingerprint": "sha256:abc",
                "aggregates": {
                    "mean_episode_return": {"iqm": -42.5},
                    "success_rate": {"iqm": 0.75},
                    "inference_hz": {"mean": 4800.0},
                },
            }
        ),
        encoding="utf-8",
    )
    db = ExperimentIndexDB(tmp_path / "index.sqlite")
    counts = db.index_directory(root)
    assert counts == {"indexed_experiments": 2, "indexed_studies": 1, "invalid_entries": 0}
    dqn_rows = db.query_experiments(provider="dueling_dqn")
    assert len(dqn_rows) == 1 and dqn_rows[0]["observation_mode"] == "directional_fov"
    study_rows = db.query_studies(algorithm="dueling_dqn")
    assert len(study_rows) == 1 and np.isclose(study_rows[0]["return_iqm"], -42.5)
