"""Unit & smoke tests for Curriculum, VecEmbodiedEnv, MetricLogger, Study Runner,
Headless SVG Renderer, Gymnasium Adapter, and StreamingTrajectoryWriter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from embodied_ai.curriculum import CurriculumScheduler, CurriculumTier, default_curriculum_tiers, path_efficiency
from embodied_ai.datasets import StreamingTrajectoryWriter
from embodied_ai.experiment_config import TrainingExperimentConfig
from embodied_ai.gym_adapter import GymnasiumEmbodiedEnv
from embodied_ai.logging_utils import CompositeMetricLogger, JsonlMetricLogger
from embodied_ai.observation_encoder import EncodedEnvWrapper, ObservationEncoder, ObservationEncoderConfig
from embodied_ai.rollout_renderer import render_replay_to_svg
from embodied_ai.schemas import ActionRequest
from embodied_ai.study import bootstrap_ci, interquartile_mean, run_multi_seed_study
from embodied_ai.vec_env import VecEmbodiedEnv


def _obs() -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "roadmap-test",
        "step": 0,
        "observation_mode": "normal",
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
        "visible_cells": [{"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": []}],
        "recent_events": ["Movement completed."],
        "allowed_action_types": ["move", "inspect", "wait"],
    }


class _TwoStepEnv:
    def __init__(self) -> None:
        self._step = 0
        self._seed = 0

    def __enter__(self) -> _TwoStepEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def close(self) -> None:
        pass

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step = 0
        self._seed = seed
        return _obs(), {"run_id": f"e-{seed}", "seed": seed}

    def step(self, _action: ActionRequest | dict[str, Any]) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 2
        escaped = done and (self._seed % 2 == 0)
        return (
            _obs(),
            5.0 if escaped else -1.0,
            done and escaped,
            done and not escaped,
            {
                "run_id": f"e-{self._seed}",
                "action_valid": True,
                "terminal_reason": "escaped" if escaped else ("timeout" if done else None),
                "events": [],
                "evaluator": {"metrics": {"invalid_actions": 0, "exploration_coverage": 0.5, "resource_efficiency": 0.8}},
            },
        )


def test_curriculum_scheduler_promotion_and_path_efficiency():
    tiers = default_curriculum_tiers()
    assert len(tiers) == 3
    scheduler = CurriculumScheduler(
        [
            CurriculumTier("t1", {"min_rooms": 2}, promote_threshold=0.75, min_episodes=4),
            CurriculumTier("t2", {"min_rooms": 3}, promote_threshold=0.80, min_episodes=4),
        ]
    )
    assert scheduler.tier_index == 0
    for _ in range(3):
        assert scheduler.record_outcome(escaped=True) is False
    assert scheduler.record_outcome(escaped=True) is True
    assert scheduler.tier_index == 1
    assert scheduler.reset_options_for_seed(7)["generated_world"]["config"] == {"min_rooms": 3}

    assert path_efficiency(20, {"validation": {"optimal_steps": 10}}) == pytest.approx(0.5)
    assert path_efficiency(5, {"validation": {"optimal_steps": 10}}) == pytest.approx(1.0)
    assert path_efficiency(10, None) is None


def test_vec_embodied_env_parallel_stepping_and_auto_reset():
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    with VecEmbodiedEnv(
        lambda: EncodedEnvWrapper(_TwoStepEnv(), encoder=enc, use_slam_memory=True, slam_radius=2),
        num_envs=3,
        auto_reset=True,
    ) as vec:
        obs_list, infos = vec.reset_all(seeds=[0, 1, 2])
        assert len(obs_list) == 3
        stacked_obs, stacked_masks = vec.stack_encoded(infos)
        assert stacked_obs.shape[0] == 3 and stacked_masks.shape == (3, 9)

        # Step 1 (non-terminal)
        _, rewards1, term1, trunc1, _ = vec.step_all([ActionRequest(type="wait")] * 3)
        assert rewards1.shape == (3,)
        assert not np.any(term1) and not np.any(trunc1)

        # Step 2 (terminal -> auto-reset preserves final_observation & final_info)
        _, _, term2, trunc2, infos2 = vec.step_all([ActionRequest(type="wait")] * 3)
        assert np.all(term2 | trunc2)
        assert all("final_observation" in info and "final_info" in info for info in infos2)


def test_metric_loggers_write_jsonl(tmp_path: Path):
    p1, p2 = tmp_path / "m1.jsonl", tmp_path / "m2.jsonl"
    l1, l2 = JsonlMetricLogger(p1), JsonlMetricLogger(p2)
    comp = CompositeMetricLogger([l1, l2])
    comp.log({"loss": 0.25, "reward": 1.0}, step=10)
    comp.close()
    row1 = json.loads(p1.read_text(encoding="utf-8").strip())
    row2 = json.loads(p2.read_text(encoding="utf-8").strip())
    assert row1["step"] == 10 and row1["loss"] == 0.25 and row2["reward"] == 1.0


def test_multi_seed_study_runner_produces_iqm_ci_and_markdown(tmp_path: Path):
    assert interquartile_mean([0.0, 1.0, 2.0, 100.0]) == pytest.approx(1.5)
    lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0], seed=0)
    assert lo <= 2.5 <= hi

    cfg = TrainingExperimentConfig(
        experiment_name="smoke-study",
        algorithm="dueling_dqn",
        episodes=2,
        max_steps=4,
        grid_radius=2,
        use_slam_memory=True,
        slam_radius=2,
        hidden_dim=16,
        replay_capacity=32,
        batch_size=2,
        warmup_steps=2,
    )
    report = run_multi_seed_study(
        _TwoStepEnv,
        cfg,
        train_policy_seeds=[0, 1],
        eval_seeds=[10, 11],
        output_dir=tmp_path / "study",
    )
    assert report["algorithm"] == "dueling_dqn"
    assert "iqm" in report["aggregates"]["success_rate"]
    assert (tmp_path / "study" / "study_report.json").is_file()
    assert (tmp_path / "study" / "study_table.md").is_file()
    assert (tmp_path / "study" / "study_metrics.jsonl").is_file()


def test_headless_svg_replay_renderer(tmp_path: Path):
    replay = {
        "timeline": [
            {
                "run_id": "svg-run",
                "step": 0,
                "width": 5,
                "height": 4,
                "walls": [{"x": 0, "y": 0}],
                "doors": [{"position": {"x": 4, "y": 2}, "open": False, "is_exit": True}],
                "items": [{"position": {"x": 2, "y": 1}}],
                "hazards": [{"position": {"x": 3, "y": 2}, "active": True}],
                "agent": {"position": {"x": 1, "y": 1}},
                "terminal_reason": None,
            },
            {
                "run_id": "svg-run",
                "step": 1,
                "width": 5,
                "height": 4,
                "walls": [{"x": 0, "y": 0}],
                "doors": [{"position": {"x": 4, "y": 2}, "open": True, "is_exit": True}],
                "items": [],
                "hazards": [{"position": {"x": 3, "y": 2}, "active": False}],
                "agent": {"position": {"x": 2, "y": 1}},
                "terminal_reason": "escaped",
            },
        ]
    }
    svg_path = render_replay_to_svg(replay, tmp_path / "rollout.svg")
    text = svg_path.read_text(encoding="utf-8")
    assert text.startswith("<svg ") and "<polyline" in text and "outcome=escaped" in text


def test_gymnasium_adapter_reset_step_and_action_masks():
    env = GymnasiumEmbodiedEnv(env=_TwoStepEnv(), grid_radius=2, use_slam_memory=True, slam_radius=2)
    obs, _info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    masks = env.action_masks()
    assert masks.dtype == np.bool_ and masks.shape == (env.action_space.n,)
    next_obs, reward, terminated, truncated, _ = env.step(0)
    assert next_obs.shape == env.observation_space.shape
    assert isinstance(reward, float) and not terminated and not truncated
    env.close()


def test_streaming_trajectory_writer_shards_jsonl_and_parquet(tmp_path: Path):
    with StreamingTrajectoryWriter(tmp_path / "stream", stem="rollouts", shard_size=2) as writer:
        for step in range(1, 6):
            writer.write({"run_id": "r1", "step": step, "reward": -1, "events": []})
    assert writer.total_records == 5
    assert len(writer.shard_paths) == 3  # 2 + 2 + 1
    assert len(writer.jsonl_path.read_text(encoding="utf-8").splitlines()) == 5
    df = pd.concat([pd.read_parquet(p) for p in writer.shard_paths], ignore_index=True)
    assert len(df) == 5
