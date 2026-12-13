"""Compare a frozen GRU, visit counts and a public sensor map on paired worlds."""

from __future__ import annotations

import argparse
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import recurrent_physics as rp
from .imitation import DIM, HOLDOUTS, LEVELS
from .latent_dynamics import SearchMemory, digest, summarize
from .navigation import Point, neighbors
from .train_native import ACTIONS, _torch

# Relative offsets in the native encoder's row-major 7 x 7 observation.
OFFSETS = [(i % 7 - 3, i // 7 - 3) for i in range(49)]


@dataclass
class MapMemory(SearchMemory):
    floor: set[Point] = field(default_factory=set)
    items: set[Point] = field(default_factory=set)
    keys: set[Point] = field(default_factory=set)
    last_view: tuple[Any, ...] | None = None
    interventions: int = 0

    def record(self, x: np.ndarray) -> None:
        grid = x[10:353].reshape(7, 49)
        signature = (self.position, grid.tobytes(), x[DIM : DIM + ACTIONS].tobytes())
        if self.last_view == signature:
            return
        self.last_view = signature
        px, py = self.position
        for index in np.flatnonzero(grid[0]):
            dx, dy = OFFSETS[index]
            point = px + dx, py + dy
            if grid[1, index] or grid[4, index] == 1:
                self.floor.discard(point)
            else:
                self.floor.add(point)
            if grid[3, index]:
                self.items.add(point)
            else:
                self.items.discard(point)
                self.keys.discard(point)
        # Closed containers share a feature with doors. Adjacent masks resolve passability.
        for slot, (target, cell) in enumerate(zip(neighbors(self.position), (17, 31, 25, 23), strict=True)):
            if x[DIM + slot] and grid[0, cell]:
                self.floor.add(target)
            elif not x[DIM + slot]:
                self.floor.discard(target)
        if x[DIM + 7]:
            self.keys.add(self.position)
        else:
            self.keys.discard(self.position)
            self.items.discard(self.position)

    def route(self, legal: list[int]) -> int | None:
        """Find a remembered item or the nearest reachable exploration frontier."""
        seen = {self.position}
        adjacent = neighbors(self.position)
        queue = deque((adjacent[slot], slot) for slot in legal)
        frontier = None
        item = None
        while queue:
            point, first = queue.popleft()
            if point in seen or point not in self.floor:
                continue
            seen.add(point)
            if point in self.keys:
                return first
            if item is None and point in self.items and point not in self.visits:
                item = first
            if frontier is None and point not in self.visits:
                frontier = first
            queue.extend((p, first) for p in neighbors(point) if p not in seen)
        return item if item is not None else frontier


def evaluate(actor: Any, level: str, count: int, offset: int, lanes: int, mode: str, patience: int) -> list[dict[str, Any]]:
    if mode not in ("greedy", "visits", "spatial") or patience < 1:
        raise ValueError("select a valid controller and positive patience")
    memories = [MapMemory() for _ in range(count)]

    def control(index: int, x: np.ndarray, hidden: Any, scores: Any, slot: int, previous: int) -> int:
        memory = memories[index]
        if previous >= 0:
            memory.observe(x[:DIM], previous)
        if mode == "spatial":
            memory.record(x)
        if memory.stalled < patience or slot in (6, 7):
            return slot
        memory.interventions += 1
        legal = np.flatnonzero(x[DIM : DIM + 4]).tolist()
        if not legal:
            return slot
        targets = neighbors(memory.position)
        values = scores.flatten().numpy()[legal] * 0.07
        for i, candidate in enumerate(legal):
            values[i] += 1 / (1 + memory.visits[targets[candidate]])
        selected = legal[int(values.argmax())]
        if mode == "spatial":
            route = memory.route(legal)
            if route is not None:
                selected = route
        memory.changes += int(selected != slot)
        return int(selected)

    result = rp.evaluate(
        actor, level, count, offset=offset, lanes=lanes, terminal_sensors=True, controller=None if mode == "greedy" else control
    )
    rows: list[dict[str, Any]] = result["episodes"]
    for row, memory in zip(rows, memories, strict=True):
        row.update(searches=memory.interventions, changes=memory.changes)
    return rows


def compare(actor: Any, *, count: int = 64, offset: int = 0, lanes: int = 32, patience: int = 12, holdout: bool = False) -> dict[str, Any]:
    if not 1 <= count <= 1000 or offset < 0 or offset + count > 1000:
        raise ValueError("stay within the validation seed range")
    rows = []
    for level in HOLDOUTS if holdout else LEVELS:
        runs = [evaluate(actor, level, count, offset, lanes, mode, patience) for mode in ("greedy", "visits", "spatial")]
        for greedy, visits, spatial in zip(*runs, strict=True):
            rows.append(dict(level=level, greedy=greedy, visits=visits, spatial=spatial))
    comparisons = {}
    for base, candidate in (("greedy", "visits"), ("greedy", "spatial"), ("visits", "spatial")):
        pairs = [dict(greedy=r[base], lookahead=r[candidate]) for r in rows]
        metrics = summarize(pairs)
        metrics["baseline_escapes"] = metrics.pop("greedy_escapes")
        metrics["candidate_escapes"] = metrics.pop("lookahead_escapes")
        metrics["transitions"] = dict(Counter(f"{r[base]['outcome']} -> {r[candidate]['outcome']}" for r in rows))
        comparisons[f"{candidate}_vs_{base}"] = metrics
    failures = {}
    for mode in ("greedy", "visits", "spatial"):
        dead = [row[mode] for row in rows if row[mode]["outcome"] == "dead"]
        failures[mode] = dict(
            deaths=len(dead),
            deaths_at_zero_hydration=sum(r["resources"]["hydration"] == 0 for r in dead),
            death_ticks=dict(Counter(r["ticks"] for r in dead)),
        )
    return dict(comparisons=comparisons, failures=failures, episodes=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    for name, default in (("count", 64), ("offset", 0), ("lanes", 32), ("patience", 12)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--holdout", action="store_true")
    args = vars(parser.parse_args())
    path = args.pop("path")
    try:
        _torch().set_num_threads(1)
        result = compare(rp.load(path), **args)
        print(json.dumps(dict(actor_sha256=digest(path), settings=args, **result), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
