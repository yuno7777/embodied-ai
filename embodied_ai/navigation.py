"""Navigation on generated key-chain worlds using only public, normal-mode observations."""

from __future__ import annotations

import heapq
from collections import Counter
from typing import Any

import numpy as np

from .observation_encoder import ObservationEncoder, discrete_action_mask, resolve_discrete_action
from .schemas import ActionRequest

Point = tuple[int, int]
DELTAS = ((0, -1), (0, 1), (1, 0), (-1, 0))
ENCODER = ObservationEncoder()
GRID_SHAPE = (10, 7, 7)
SCALARS = 14


def neighbors(point: Point) -> list[Point]:
    return [(point[0] + dx, point[1] + dy) for dx, dy in DELTAS]


class NavigationMap:
    """Fuse local sightings in a spawn-relative frame. Make a fresh map per episode."""

    def __init__(self) -> None:
        self.pose = (0, 0)
        self.visits: Counter[Point] = Counter()
        self.seen: set[Point] = set()
        self.floor: set[Point] = set()
        self.hazards: set[Point] = set()
        self.key: Point | None = None
        self.exit: Point | None = None
        self.carrying = False
        self.exit_open = False
        self.landmarks: dict[str, Point] = {}
        self.opened: set[str] = set()
        self.required = "exit_key"
        self.door = "exit"

    @staticmethod
    def _moved(obs: dict[str, Any]) -> bool:
        # The event window also contains messages from earlier actions.
        for event in reversed(obs["recent_events"]):
            if "movement completed" in event.lower():
                return True
            if "movement blocked" in event.lower():
                return False
        return True  # Only masked moves in normal mode.

    def observe(self, obs: dict[str, Any], previous: int | None = None) -> None:
        # Only issue moves through adjacent visible, passable terrain in normal
        # mode. Do not advance odometry on a publicly reported collision.
        if "motion" in obs:
            crossed = obs["motion"]["crossed"]
            if crossed is not None:
                self.pose = neighbors(self.pose)[("north", "south", "east", "west").index(crossed)]
        elif previous is not None and previous < 4 and self._moved(obs):
            self.pose = neighbors(self.pose)[previous]
        self.visits[self.pose] += 1
        inventory = obs["agent"]["inventory"]
        for cell in obs["visible_cells"]:
            rel = cell["relative_position"]
            pos = self.pose[0] + rel["x"], self.pose[1] + rel["y"]
            self.seen.add(pos)
            self.hazards.discard(pos)
            blocked = cell["terrain"] == "wall"
            for entity in cell["entities"]:
                if entity["type"] in ("item", "door"):
                    self.landmarks[entity["id"]] = pos
                if entity["type"] == "door":
                    blocked |= entity["state"] != "open"
                    if entity["state"] == "open":
                        self.opened.add(entity["id"])
                    else:
                        self.opened.discard(entity["id"])
                if entity["type"] == "hazard" and entity["state"] != "inactive":
                    self.hazards.add(pos)
            if blocked:
                self.floor.discard(pos)
            else:
                self.floor.add(pos)

        # The generated public task names the lock sequence. Forget completed
        # subgoals, retaining already observed positions for subsequent stages.
        self.required, self.door = "exit_key", "exit"
        for name in ("service", "vault"):
            if f"{name} key" in obs.get("goal", "").lower() and f"{name}_door" not in self.opened:
                self.required, self.door = f"{name}_key", f"{name}_door"
                break
        self.carrying = self.required in inventory
        self.key = self.landmarks.get(self.required)
        self.exit = self.landmarks.get(self.door)
        self.exit_open = self.door in self.opened

    def mask(self, obs: dict[str, Any]) -> np.ndarray:
        mask = discrete_action_mask(obs)
        # The generic encoder also offers nearby open containers and locked
        # doors. Only admit interactions that can advance this puzzle.
        if not self.carrying or self.exit_open or self.exit not in neighbors(self.pose):
            mask[6] = 0
        if self.carrying or self.pose != self.key:
            mask[7] = 0
        mask[8] = 0  # Keys are used by opening doors, never consumed.
        return mask

    def action(self, obs: dict[str, Any], slot: int) -> ActionRequest:
        if slot == 6:
            return ActionRequest(type="open", target_id=self.door)
        if slot == 7:
            return ActionRequest(type="pickup", item_id=self.required)
        return resolve_discrete_action(obs, slot)

    @property
    def goal(self) -> Point | None:
        return self.exit if self.carrying else self.key

    def features(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Seven public channels plus visit, key and exit maps. No route labels."""
        encoded = ENCODER.encode(obs)
        grid = np.zeros(GRID_SHAPE, dtype=np.float32)
        grid[:7] = encoded[10:].reshape(7, 7, 7)
        x, y = self.pose
        for (px, py), n in self.visits.items():
            if abs(px - x) <= 3 and abs(py - y) <= 3:
                grid[7, py - y + 3, px - x + 3] = min(1, n / 3)
        for i, point in enumerate((None if self.carrying else self.key, self.exit), 8):
            if point and abs(point[0] - x) <= 3 and abs(point[1] - y) <= 3:
                grid[i, point[1] - y + 3, point[0] - x + 3] = 1
        gx, gy = self.goal or self.pose
        scalars = np.empty(SCALARS, dtype=np.float32)
        scalars[:10] = encoded[:10]
        scalars[10:] = (self.goal is not None, np.sign(gx - x), np.sign(gy - y), self.exit_open)
        return grid, scalars, self.mask(obs)

    def plan(self, obs: dict[str, Any], scores: np.ndarray | None = None, *, mask: np.ndarray | None = None) -> int:
        """Find a low-risk route to the objective or the nearest unexplored boundary.

        Optional policy and predicted outcome scores break close route ties.
        """
        if mask is None:
            mask = self.mask(obs)
        if not self.carrying and self.pose == self.key and mask[7]:
            return 7
        adjacent = neighbors(self.pose)
        if self.carrying and self.exit in adjacent and not self.exit_open and mask[6]:
            return 6
        targets = set()
        if self.goal is not None:
            if self.carrying and not self.exit_open:
                targets.update(self.floor.intersection(neighbors(self.goal)))
            else:
                targets.add(self.goal)
        if not targets:
            targets = {p for p in self.floor if any(q not in self.seen for q in neighbors(p))}
        # Reverse Dijkstra gives a cost-to-go for every legal first move.
        distance = dict.fromkeys(targets, 0.0)
        queue = [(0.0, p) for p in sorted(targets)]
        while queue:
            cost, p = heapq.heappop(queue)
            if cost > distance[p]:
                continue
            new = cost + 1 + 4 * (p in self.hazards)
            for q in neighbors(p):
                if q in self.floor and new < distance.get(q, float("inf")):
                    distance[q] = new
                    heapq.heappush(queue, (new, q))
        options = []
        for slot, point in enumerate(adjacent):
            if not mask[slot] or point not in self.floor:
                continue
            cost = distance.get(point, 1000.0) + 4 * (point in self.hazards)
            cost += min(0.9, self.visits[point] * 0.3)
            if scores is not None:
                cost -= 0.35 * float(np.tanh(scores[slot]))
            options.append((cost, slot))
        return min(options)[1] if options else 5
