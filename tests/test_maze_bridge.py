"""Unit & smoke tests for the enlite-ai/maze architecture bridge
(CoreEnv, Observation/Action SpaceInterfaces, EventService, KPIRecorder, EmbodiedMazeEnv).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from embodied_ai.maze_bridge import (
    DictSpatialObsConversion,
    DiscreteActionConversion,
    EmbodiedMazeEnv,
    EventService,
    FlatVectorObsConversion,
    KPIRecorder,
    has_maze_rl,
)
from embodied_ai.schemas import ActionRequest


def _obs() -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "maze-test",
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
        "visible_cells": [
            {"relative_position": {"x": 0, "y": 0}, "terrain": "floor", "entities": []},
            {"relative_position": {"x": 1, "y": 0}, "terrain": "floor", "entities": []},
        ],
        "recent_events": ["Movement completed."],
        "allowed_action_types": ["move", "inspect", "wait"],
    }


class _MockCoreEnv:
    def __init__(self) -> None:
        self._step = 0
        self._seed = 0

    def __enter__(self) -> _MockCoreEnv:
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def close(self) -> None:
        pass

    def reset(self, *, seed: int = 0, options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step = 0
        self._seed = seed
        return _obs(), {"run_id": f"m-{seed}", "world_manifest": {"validation": {"optimal_steps": 2}}}

    def step(self, action: ActionRequest) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step += 1
        done = self._step >= 2
        events = [{"type": "ItemPickedUp"}] if self._step == 1 else [{"type": "DoorOpened"}]
        return (
            _obs(),
            10.0 if done else -1.0,
            done,
            False,
            {
                "run_id": f"m-{self._seed}",
                "action_valid": True,
                "terminal_reason": "escaped" if done else None,
                "events": events,
            },
        )


def test_dict_spatial_and_flat_observation_conversions():
    dict_conv = DictSpatialObsConversion(grid_radius=2, use_slam_memory=True, slam_radius=3)
    spaces = dict_conv.space()
    assert set(spaces) == {"scalars", "grid", "action_mask", "slam_scalars", "slam_grid"}
    out = dict_conv.reset(_obs())
    assert out["scalars"].shape == spaces["scalars"].shape
    assert out["grid"].shape == spaces["grid"].shape
    assert out["slam_grid"].shape == spaces["slam_grid"].shape

    flat_conv = FlatVectorObsConversion(grid_radius=2, use_slam_memory=True, slam_radius=3)
    vec = flat_conv.reset(_obs())
    assert vec.shape == flat_conv.space().shape
    assert vec.dtype == np.float32


def test_discrete_action_conversion_supports_maze_dict_and_int():
    conv = DiscreteActionConversion()
    assert conv.space()["action"].n == 9
    act_from_dict = conv.convert({"action": 2}, _obs())
    act_from_int = conv.convert(2, _obs())
    assert act_from_dict == act_from_int == ActionRequest(type="move", direction="east")
    assert isinstance(has_maze_rl(), bool)


def test_embodied_maze_env_emits_events_and_records_kpis():
    bus = EventService()
    kpi = KPIRecorder(bus)
    with EmbodiedMazeEnv(_MockCoreEnv(), event_service=bus, kpi_recorder=kpi) as env:
        obs, _ = env.reset(seed=7)
        assert "grid" in obs and "slam_grid" in obs
        _, r1, term1, trunc1, _ = env.step({"action": 2})
        assert r1 == -1.0 and not term1 and not trunc1
        _, r2, term2, trunc2, info2 = env.step({"action": 2})
        assert r2 == 10.0 and term2 and not trunc2
        summary = info2["kpis"]
        assert summary["episodes"] == 1
        assert summary["escape_rate"] == pytest.approx(1.0)
        assert summary["items_acquired_per_episode"] == pytest.approx(1.0)
        assert summary["doors_opened_per_episode"] == pytest.approx(1.0)
        assert summary["mean_path_efficiency"] == pytest.approx(1.0)
