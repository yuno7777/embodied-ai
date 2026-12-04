"""Non-privileged Egocentric Cognitive Map / SLAM memory over public observations.

Tracks spawn-relative odometry strictly from submitted move actions and public
sensor feedback (never reading privileged coordinates or evaluator metrics).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .schemas import ActionRequest

SLAM_SCALAR_FEATURES = 4
SLAM_GRID_CHANNELS = 6

_DIRECTION_DELTAS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "west": (-1, 0),
    "east": (1, 0),
}


@dataclass(frozen=True)
class EgocentricSLAMConfig:
    """Configuration for the spawn-relative belief map crop."""

    map_radius: int = 5
    max_visit_count: int = 5
    max_expected_cells: int = 64

    def __post_init__(self) -> None:
        if self.map_radius < 1 or self.map_radius > 16:
            raise ValueError("map_radius must be between 1 and 16")
        if self.max_visit_count < 1:
            raise ValueError("max_visit_count must be >= 1")
        if self.max_expected_cells < 1:
            raise ValueError("max_expected_cells must be >= 1")


@dataclass
class _CellBelief:
    terrain: str = "floor"
    has_item: bool = False
    door_state: float = 0.0  # 1.0 closed/locked, 0.5 open, 0.0 none
    hazard_state: float = 0.0  # 1.0 active, 0.25 inactive, 0.0 none
    visit_count: int = 0
    last_seen_step: int = 0


class EgocentricSLAMMemory:
    """Sparse spawn-relative belief map fused exclusively from public observations.

    Pose starts at (0, 0) on every episode reset. Each step updates pose using
    public move feedback and fuses ``visible_cells`` into persistent cell beliefs,
    giving policies spatial memory beyond the current vision radius and resilience
    against ``noisy`` observation cell dropout.
    """

    def __init__(self, config: EgocentricSLAMConfig | None = None) -> None:
        self.config = config or EgocentricSLAMConfig()
        self.grid_size = 2 * self.config.map_radius + 1
        self.pose: tuple[int, int] = (0, 0)
        self.step_count: int = 0
        self._cells: dict[tuple[int, int], _CellBelief] = {}
        self._grid_buf = np.zeros(self.grid_shape, dtype=np.float32)
        self._scalar_buf = np.zeros(SLAM_SCALAR_FEATURES, dtype=np.float32)

    def intrinsic_bonus(self, beta: float = 0.1) -> float:
        """Count-based exploration bonus beta / sqrt(N(x, y)) from spawn-relative visits."""
        if beta <= 0.0:
            return 0.0
        belief = self._cells.get(self.pose)
        visits = belief.visit_count if belief is not None and belief.visit_count > 0 else 1
        return float(beta / np.sqrt(float(visits)))

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        return (SLAM_GRID_CHANNELS, self.grid_size, self.grid_size)

    @property
    def feature_dim(self) -> int:
        return SLAM_SCALAR_FEATURES + SLAM_GRID_CHANNELS * self.grid_size * self.grid_size

    @property
    def explored_cells(self) -> int:
        return len(self._cells)

    def reset(self, initial_observation: dict[str, Any]) -> None:
        """Clear belief map and initialize at spawn-relative origin (0, 0)."""
        self.pose = (0, 0)
        self.step_count = 0
        self._cells.clear()
        self._record_visit(self.pose)
        self._fuse_observation(initial_observation)

    def update(
        self,
        action: ActionRequest | dict[str, Any],
        next_observation: dict[str, Any],
        *,
        action_valid: bool | None = None,
    ) -> None:
        """Update spawn-relative odometry and fuse newly observed public cells."""
        self.step_count += 1
        req = action if isinstance(action, ActionRequest) else ActionRequest.model_validate(action)
        if req.type == "move" and req.direction in _DIRECTION_DELTAS:
            moved = self._infer_move_succeeded(next_observation, action_valid=action_valid)
            if moved:
                dx, dy = _DIRECTION_DELTAS[req.direction]
                self.pose = (self.pose[0] + dx, self.pose[1] + dy)
        self._record_visit(self.pose)
        self._fuse_observation(next_observation)

    @staticmethod
    def _infer_move_succeeded(observation: dict[str, Any], *, action_valid: bool | None) -> bool:
        if action_valid is not None:
            return bool(action_valid)
        recent = observation.get("recent_events", []) if isinstance(observation, dict) else []
        if isinstance(recent, list) and recent:
            last_msg = str(recent[-1])
            if "blocked" in last_msg.lower() or "invalid" in last_msg.lower():
                return False
            if "movement completed" in last_msg.lower() or "moved" in last_msg.lower():
                return True
        return False

    def _record_visit(self, coord: tuple[int, int]) -> None:
        belief = self._cells.get(coord)
        if belief is None:
            belief = _CellBelief(terrain="floor", visit_count=1, last_seen_step=self.step_count)
            self._cells[coord] = belief
        else:
            belief.visit_count += 1
            belief.last_seen_step = self.step_count

    def _fuse_observation(self, observation: dict[str, Any]) -> None:
        visible_cells = observation.get("visible_cells", []) if isinstance(observation, dict) else []
        if not isinstance(visible_cells, list):
            return
        px, py = self.pose
        for cell in visible_cells:
            if not isinstance(cell, dict):
                continue
            rel = cell.get("relative_position", {})
            if not isinstance(rel, dict):
                continue
            rx, ry = rel.get("x"), rel.get("y")
            if not isinstance(rx, int) or not isinstance(ry, int):
                continue
            world_rel = (px + rx, py + ry)
            belief = self._cells.get(world_rel)
            if belief is None:
                belief = _CellBelief()
                self._cells[world_rel] = belief
            terrain = cell.get("terrain")
            if isinstance(terrain, str):
                belief.terrain = terrain
            belief.last_seen_step = self.step_count

            # Overwrite entity flags whenever cell is directly re-observed
            has_item = False
            door_state = 0.0
            hazard_state = 0.0
            entities = cell.get("entities", [])
            if isinstance(entities, list):
                for entity in entities:
                    if not isinstance(entity, dict):
                        continue
                    etype = entity.get("type")
                    estate = entity.get("state")
                    if etype == "item":
                        has_item = True
                    elif etype in {"door", "container"}:
                        door_state = max(door_state, 0.5 if estate == "open" else 1.0)
                    elif etype == "hazard":
                        hazard_state = max(hazard_state, 0.25 if estate == "inactive" else 1.0)
            belief.has_item = has_item
            belief.door_state = door_state
            belief.hazard_state = hazard_state

    def encode_memory_grid(self) -> np.ndarray:
        """Encode an egocentric (6, H, W) float32 crop centered on current pose."""
        radius = self.config.map_radius
        grid = self._grid_buf
        grid.fill(0.0)
        px, py = self.pose
        visit_cap = float(self.config.max_visit_count)

        for (cx, cy), belief in self._cells.items():
            gx = (cx - px) + radius
            gy = (cy - py) + radius
            if not (0 <= gx < self.grid_size and 0 <= gy < self.grid_size):
                continue
            grid[0, gy, gx] = 1.0  # explored
            grid[1, gy, gx] = float(min(belief.visit_count, self.config.max_visit_count) / visit_cap)
            if belief.terrain == "wall":
                grid[2, gy, gx] = 1.0
            if belief.has_item:
                grid[3, gy, gx] = 1.0
            if belief.door_state > 0.0:
                grid[4, gy, gx] = belief.door_state
            if belief.hazard_state > 0.0:
                grid[5, gy, gx] = belief.hazard_state
        return grid.copy()

    def encode_summary_scalars(self) -> np.ndarray:
        """Encode 4 normalized global-memory summary scalars in [0, 1]."""
        explored_ratio = min(1.0, len(self._cells) / float(self.config.max_expected_cells))
        current = self._cells.get(self.pose)
        visit_ratio = min(1.0, (current.visit_count if current else 0) / float(self.config.max_visit_count))
        remembered_items = sum(1 for b in self._cells.values() if b.has_item)
        remembered_doors = sum(1 for b in self._cells.values() if b.door_state > 0.0)
        buf = self._scalar_buf
        buf[0] = explored_ratio
        buf[1] = visit_ratio
        buf[2] = min(1.0, remembered_items / 4.0)
        buf[3] = min(1.0, remembered_doors / 4.0)
        return buf.copy()

    def encode(self) -> np.ndarray:
        """Encode flattened [summary_scalars, memory_grid] float32 feature vector."""
        return np.concatenate([self.encode_summary_scalars(), self.encode_memory_grid().reshape(-1)]).astype(
            np.float32, copy=False
        )
