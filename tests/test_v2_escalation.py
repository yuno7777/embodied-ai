"""Unit & smoke tests for Embodied Worlds V2 escalation features:
DirectionalFov, dense reward shaping schemas, FastEmbodiedEnv fallback,
IQL offline RL, HierarchicalController, learning-curve SVGs, animated SVG rollouts,
and optional PyTorch guard.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from embodied_ai.environment import EmbodiedEnvConfig
from embodied_ai.evaluator import evaluate_policy
from embodied_ai.experiment_config import TrainingExperimentConfig
from embodied_ai.fast_env import has_sim_py, make_env
from embodied_ai.hierarchical import HierarchicalController, Subgoal, heuristic_subgoal_manager
from embodied_ai.observation_encoder import ObservationEncoder, ObservationEncoderConfig
from embodied_ai.offline_rl import IQLPolicy, train_iql
from embodied_ai.providers import CautiousProvider
from embodied_ai.rollout_renderer import render_replay_to_animated_svg
from embodied_ai.schemas import ActionRequest, RewardConfig, WorldGeneratorConfig
from embodied_ai.study import run_multi_seed_study
from embodied_ai.torch_policies import CNNGRUPPOConfig, build_cnn_gru_ppo, has_torch


def _obs(*, health: int = 100, inventory: list[str] | None = None, has_key_on_floor: bool = False) -> dict[str, Any]:
    entities = [{"id": "brass_key", "type": "item"}] if has_key_on_floor else []
    return {
        "protocol_version": 1,
        "run_id": "v2-test",
        "step": 0,
        "observation_mode": "directional_fov",
        "agent": {
            "facing": "east",
            "health": health,
            "energy": 90,
            "hydration": 90,
            "inventory": inventory or [],
            "max_inventory": 4,
            "max_inventory_weight": 10,
            "status_effects": [],
        },
        "goal": "Escape",
        "visible_cells": [
            {"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": entities},
            {"relative_position": {"x": 1, "y": 0}, "terrain": "floor", "entities": []},
        ],
        "recent_events": ["Movement completed."],
        "allowed_action_types": ["move", "inspect", "wait", "pickup", "open", "use_item"],
    }


class _TinyEnv:
    def __init__(self) -> None:
        self._step = 0
        self._seed = 0

    def __enter__(self) -> _TinyEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def close(self) -> None:
        pass

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step = 0
        self._seed = seed
        return _obs(), {"run_id": f"v2-{seed}", "seed": seed}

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
                "run_id": f"v2-{self._seed}",
                "action_valid": True,
                "terminal_reason": "escaped" if escaped else ("timeout" if done else None),
                "events": [],
                "evaluator": {"metrics": {"invalid_actions": 0, "exploration_coverage": 0.5, "resource_efficiency": 0.8}},
            },
        )


def test_v2_schemas_support_directional_fov_dense_shaping_and_five_rooms():
    cfg = EmbodiedEnvConfig(observation_mode="directional_fov")
    assert cfg.observation_mode == "directional_fov"

    dense = RewardConfig.model_validate(json.loads(Path("configs/rewards/dense-shaping-v1.json").read_text(encoding="utf-8")))
    assert dense.distance_shaping_weight == 2

    gen = WorldGeneratorConfig(
        generator_version=1,
        min_width=13,
        max_width=17,
        min_height=7,
        max_height=9,
        max_attempts=16,
        min_rooms=4,
        max_rooms=5,
        hazard_kinds=["electrical", "fire"],
    )
    assert gen.max_rooms == 5


def test_fast_env_fallback_returns_http_env_when_native_missing():
    env = make_env(EmbodiedEnvConfig(observation_mode="directional_fov"), prefer_native=False)
    assert env.config.observation_mode == "directional_fov"
    env.close()
    assert isinstance(has_sim_py(), bool)


def test_iql_offline_rl_train_save_load_and_evaluate(tmp_path: Path):
    enc = ObservationEncoder(ObservationEncoderConfig(grid_radius=2))
    records = [
        {
            "run_id": "iql-1",
            "step": step,
            "observation": _obs(),
            "next_observation": _obs(),
            "chosen_action": {"type": "move", "direction": "east"},
            "reward": 2.0 if step == 6 else -1.0,
            "done": step == 6,
            "terminal_reason": "escaped" if step == 6 else None,
        }
        for step in range(1, 7)
    ]
    policy, stats = train_iql(records, encoder=enc, hidden_dim=16, epochs=8, batch_size=3)
    assert stats["samples"] == 6.0 and stats["optim_steps"] >= 1.0

    ckpt = policy.save(tmp_path / "iql.json")
    restored = IQLPolicy.load(ckpt)
    eval_report = evaluate_policy(_TinyEnv, restored, seeds=[0, 1], max_steps=4, encoder=enc)
    assert eval_report["policy"] == "iql" and eval_report["episodes"] == 2


def test_hierarchical_controller_subgoals_and_planner_metadata():
    assert heuristic_subgoal_manager(_obs(health=30, inventory=["ration_pack"])) == Subgoal.RECOVER_VITALS
    assert heuristic_subgoal_manager(_obs(inventory=["brass_key"])) == Subgoal.UNLOCK_EXIT
    assert heuristic_subgoal_manager(_obs(has_key_on_floor=True)) == Subgoal.ACQUIRE_KEY

    ctrl = HierarchicalController(CautiousProvider(), manager_interval=2)
    decision = ctrl.decide(_obs(has_key_on_floor=True))
    assert ctrl.active_subgoal == Subgoal.ACQUIRE_KEY
    assert decision.action.type == "pickup"
    assert decision.agent_metadata is not None and decision.agent_metadata.planner is not None
    assert decision.agent_metadata.planner.name == "hierarchical_controller"


def test_study_learning_curve_checkpoints_and_svg(tmp_path: Path):
    cfg = TrainingExperimentConfig(
        experiment_name="v2-curve-test",
        algorithm="masked_ppo",
        episodes=4,
        max_steps=4,
        grid_radius=2,
        use_slam_memory=True,
        slam_radius=2,
        hidden_dim=16,
        rollout_steps=4,
        update_epochs=2,
        minibatch_size=2,
    )
    report = run_multi_seed_study(
        _TinyEnv,
        cfg,
        train_policy_seeds=[0, 1],
        eval_seeds=[10, 11],
        output_dir=tmp_path / "curve-study",
        eval_checkpoints=2,
    )
    assert len(report["learning_curve"]) == 2
    svg_path = tmp_path / "curve-study" / "learning_curve.svg"
    assert svg_path.is_file() and "<polygon" in svg_path.read_text(encoding="utf-8")


def test_animated_svg_rollout_renderer(tmp_path: Path):
    replay = {
        "timeline": [
            {"step": 0, "width": 5, "height": 4, "walls": [], "doors": [], "items": [], "agent": {"position": {"x": 1, "y": 1}, "health": 100, "energy": 90, "hydration": 90}},
            {"step": 1, "width": 5, "height": 4, "walls": [], "doors": [], "items": [], "agent": {"position": {"x": 2, "y": 1}, "health": 100, "energy": 88, "hydration": 89}, "terminal_reason": "escaped"},
        ]
    }
    out = render_replay_to_animated_svg(replay, tmp_path / "anim.svg", fps=2.0)
    content = out.read_text(encoding="utf-8")
    assert "@keyframes step-show" in content and "HP 100" in content


def test_torch_optional_guard():
    if not has_torch():
        with pytest.raises(RuntimeError, match="PyTorch is required"):
            build_cnn_gru_ppo(CNNGRUPPOConfig())
