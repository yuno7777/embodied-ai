"""Compare frozen-policy survival with resource and navigation interventions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from . import recurrent_physics as rp
from .imitation import HOLDOUTS, LEVELS
from .latent_dynamics import digest
from .native_rollouts import MOTION_FEATURES
from .navigation import DELTAS, Point
from .train_native import _torch


@dataclass
class Progress:
    """Follow public crossings up to each decision, resetting history at interactions."""

    cell: Point = (0, 0)
    seen: set[Point] = field(default_factory=lambda: {(0, 0)})
    route: list[Point] = field(default_factory=lambda: [(0, 0)])
    contacts: int = 0
    loops: int = 0
    water_attempts: int = 0
    previous: int = -1
    decisions: int = 0
    key_changes: list[int] = field(default_factory=list)
    first_redirect: dict[str, str] | None = None
    detours: list[int] = field(default_factory=list)
    idle: int = 0
    longest_idle: int = 0

    def observe(self, motion: Any, previous: int) -> None:
        self.contacts += int(motion[7])
        if previous in (6, 7, 8):
            self.route = [self.cell]
            self.idle = 0
        for index, crossed in enumerate(motion[8:12]):
            if not crossed:
                continue
            dx, dy = DELTAS[index]
            self.cell = self.cell[0] + dx, self.cell[1] + dy
            self.seen.add(self.cell)
            self.route.append(self.cell)
            # Three consecutive traversals of a short repeating sequence of cells.
            if any(len(self.route) >= 3 * n and self.route[-3 * n :] == self.route[-n:] * 3 for n in (2, 4, 6)):
                self.loops += 1
                self.route = [self.cell]
            self.idle = 0
            return
        if previous not in (6, 7, 8):
            self.idle += 1
            self.longest_idle = max(self.longest_idle, self.idle)


def toward_water(memory: Progress, x: Any, slot: int, observation: Callable[[], str]) -> int:
    """Spend at most three movement overrides on a visible neighboring flask."""
    if memory.water_attempts or len(memory.detours) >= 3 or slot in (6, 7, 8):
        return slot
    selected = adjacent_item(x, slot, observation, lambda name: name == "water")
    if selected != slot:
        memory.detours.append(memory.decisions)
    return selected


def redirect_context(x: Any, slot: int, selected: int) -> dict[str, str]:
    """Compare a key override with the policy proposal and current velocity."""
    if selected == 7:
        return dict(change="pickup", momentum="na")
    dx, dy = DELTAS[selected]
    change = "start" if slot >= 4 else "reverse" if DELTAS[slot] == (-dx, -dy) else "turn"
    motion = x[rp.DIM - len(MOTION_FEATURES) : rp.DIM]
    dot = dx * motion[MOTION_FEATURES.index("velocity_x")] + dy * motion[MOTION_FEATURES.index("velocity_y")]
    return dict(change=change, momentum="with" if dot > 0 else "against" if dot < 0 else "zero")


def toward_key(memory: Progress, x: Any, slot: int, observation: Callable[[], str]) -> int:
    """Prioritize a visible key without replacing an existing interaction."""
    if len(memory.key_changes) >= 12 or slot in (6, 7, 8):
        return slot
    # The native key-action mask admits only keys in slot 7.
    selected = 7 if x[rp.DIM + 7] else adjacent_item(x, slot, observation, lambda name: name.endswith("_key"))
    if selected != slot:
        if not memory.key_changes:
            memory.first_redirect = redirect_context(x, slot, selected)
        memory.key_changes.append(memory.decisions)
    return selected


def adjacent_item(x: Any, slot: int, observation: Callable[[], str], matches: Callable[[str], bool]) -> int:
    # Item channel of the 7x7 public grid, centered at (3, 3).
    center = 10 + 3 * 49 + 24
    cells = None
    for direction, (dx, dy) in enumerate(DELTAS):
        if direction == slot or not x[rp.DIM + direction] or not x[center + dy * 7 + dx]:
            continue
        if cells is None:
            cells = json.loads(observation())["visible_cells"]
        for cell in cells:
            pos = cell["relative_position"]
            if (pos["x"], pos["y"]) == (dx, dy) and any(e["type"] == "item" and matches(e["id"]) for e in cell["entities"]):
                return direction
    return slot


def exit_distance(x: Any, observation: Callable[[], str]) -> int | None:
    """Resolve item IDs only when the public item grid is nonempty."""
    start = 10 + 3 * 49
    if not x[start : start + 49].any():
        return None
    for cell in json.loads(observation())["visible_cells"]:
        if any(e["type"] == "item" and e["id"] == "exit_key" for e in cell["entities"]):
            pos = cell["relative_position"]
            return abs(pos["x"]) + abs(pos["y"])
    return None


def exit_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Split first visibility from confirmed collection on three-key layouts."""
    seen = [r for r in rows if r["exit_seen"] is not None]
    missed = [r for r in seen if len(r["pickups"]) < 3]
    delays = []
    for row in rows:
        if len(row["pickups"]) < 3:
            continue
        seen_at = row["exit_seen"]
        if seen_at is None or seen_at > row["pickups"][2]:
            raise ValueError(f"exit key pickup before visibility at seed {row['seed']}")
        delays.append(row["pickups"][2] - seen_at)
    return dict(
        episodes=len(rows),
        seen=len(seen),
        unseen=len(rows) - len(seen),
        picked=len(delays),
        seen_without_pickup=len(missed),
        missed_with_ten_ticks=sum(r["ticks"] - r["exit_seen"] >= 10 for r in missed),
        median_pickup_delay=median(delays) if delays else None,
    )


def key_routes(row: dict[str, Any], positions: list[Point]) -> list[dict[str, Any]]:
    """Count public cell transitions after each pickup up to the next door decision."""
    if len(positions) != row["ticks"]:
        raise ValueError("missing decision positions")
    routes = []
    for pickup in row["pickups"]:
        opened = next((tick for tick in row["opens"] if tick > pickup), None)
        # Events are one-based. positions[pickup] is the first decision after pickup.
        path = positions[pickup:opened]
        cells = [point for i, point in enumerate(path) if not i or point != path[i - 1]]
        routes.append(
            dict(
                pickup=pickup,
                opened=opened,
                crossings=max(0, len(cells) - 1),
                revisits=len(cells) - len(set(cells)),
                backtracks=sum(a == b for a, b in zip(cells, cells[2:], strict=False)),
                elapsed=opened - pickup if opened is not None else None,
            )
        )
    return routes


def route_summary(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare route lengths only for pairs completing the same pickup ordinal."""
    result = []
    arms = [(p["baseline"]["key_routes"], p["extended"]["key_routes"]) for p in pairs]
    for index in range(max((max(len(a), len(b)) for a, b in arms), default=0)):

        def complete(routes: list[dict[str, Any]], index: int = index) -> bool:
            return len(routes) > index and routes[index]["opened"] is not None

        matched = [(a[index], b[index]) for a, b in arms if complete(a) and complete(b)]
        deltas = {}
        for field_name in ("crossings", "revisits", "backtracks", "elapsed"):
            values = [b[field_name] - a[field_name] for a, b in matched]
            deltas[field_name] = dict(
                lower=sum(v < 0 for v in values), higher=sum(v > 0 for v in values), median=median(values) if values else None
            )
        result.append(
            dict(
                pickup=index + 1,
                baseline_completed=sum(complete(a) for a, _ in arms),
                extended_completed=sum(complete(b) for _, b in arms),
                matched=len(matched),
                delta=deltas,
            )
        )
    return result


def run_arm(
    actor: Any,
    level: str,
    count: int,
    offset: int,
    lanes: int,
    amount: int,
    water: bool = False,
    drink_at: int | None = 80,
    detour: bool = False,
    keys: bool = False,
    device: str = "cpu",
    audit_routes: bool = False,
    audit_exit: bool = False,
) -> list[dict[str, Any]]:
    if audit_exit and level not in HOLDOUTS:
        raise ValueError("exit audit requires three-key holdout layouts")
    seen_at: list[int | None] = [None] * count if audit_exit else []
    distances: list[int | None] = [None] * count if audit_exit else []
    positions: list[list[Point]] = [[] for _ in range(count)] if audit_routes else []
    progress = [Progress() for _ in range(count)]

    redirect = toward_key if keys else toward_water if detour else None

    def decide(i: int, x: Any, slot: int, observation: Callable[[], str]) -> int:
        # This controller uses public features only. Avoid slicing the GRU's
        # hidden state and logits for every lane on every tick.
        memory = progress[i]
        memory.decisions += 1
        if memory.previous >= 0:
            memory.observe(x[rp.DIM - len(MOTION_FEATURES) : rp.DIM], memory.previous)
        if audit_routes:
            positions[i].append(memory.cell)
        if audit_exit and seen_at[i] is None:
            distance = exit_distance(x, observation)
            if distance is not None:
                seen_at[i] = memory.decisions
                distances[i] = distance
        if water and x[rp.DIM + 8] and (not memory.water_attempts or (drink_at is not None and round(float(x[2]) * 100) <= drink_at)):
            memory.water_attempts += 1
            slot = 8
        if redirect is not None:
            slot = redirect(memory, x, slot, observation)
        memory.previous = slot
        return slot

    result = rp.evaluate(
        actor,
        level,
        count,
        offset=offset,
        lanes=lanes,
        trace=True,
        terminal_sensors=True,
        device=device,
        survival_refill=amount,
        water_actions=water,
        public_override=decide,
    )
    rows: list[dict[str, Any]] = result["episodes"]
    for row, memory in zip(rows, progress, strict=True):
        if keys:
            row["key_changes"] = memory.key_changes
            row["first_redirect"] = memory.first_redirect
        if detour:
            row["detour_ticks"] = memory.detours
        if water:
            row["water_ticks"] = [i for i, v in enumerate(row["trace"], 1) if v == 8]
            row["water_pickups"] = [i for i in row["pickups"] if i in row["water_ticks"]]
            row["pickups"] = [i for i in row["pickups"] if i not in row["water_ticks"]]
        row.update(visited_cells=len(memory.seen), contacts=memory.contacts, loops=memory.loops, longest_idle=memory.longest_idle)
    if audit_routes:
        for row, path in zip(rows, positions, strict=True):
            row["key_routes"] = key_routes(row, path)
    if audit_exit:
        for row, tick, distance in zip(rows, seen_at, distances, strict=True):
            row.update(exit_seen=tick, exit_distance=distance)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    deaths = [row for row in rows if row["outcome"] == "dead"]
    return dict(
        key_redirected=sum(bool(r.get("key_changes")) for r in rows),
        redirected=sum(bool(r.get("detour_ticks")) for r in rows),
        drank_water=sum(bool(r.get("drinks")) for r in rows),
        episodes_with_loops=sum(r["loops"] > 0 for r in rows),
        outcomes=dict(Counter(row["outcome"] for row in rows)),
        truncations=sum(row["truncated"] for row in rows),
        deaths_after_dehydration=sum(row["dehydration_ticks"] > 0 for row in deaths),
        death_stage=dict(Counter(f"{len(row['pickups'])} pickups, {len(row['opens'])} doors" for row in deaths)),
        median_ticks=median(row["ticks"] for row in rows),
        median_first_open=median(first) if (first := [row["opens"][0] for row in rows if row["opens"]]) else None,
        reached_tick_100=sum(row["ticks"] >= 100 for row in rows),
        survived_past_149=sum(row["ticks"] > 149 for row in rows),
    )


def milestone(pairs: list[dict[str, Any]], event: str, index: int) -> dict[str, Any]:
    """Measure timing only where both arms reached the same milestone."""
    times = [(p["baseline"][event], p["extended"][event]) for p in pairs]
    matched = [(a[index], b[index]) for a, b in times if len(a) > index and len(b) > index]
    return dict(
        baseline_reached=sum(len(a) > index for a, _ in times),
        extended_reached=sum(len(b) > index for _, b in times),
        matched=len(matched),
        earlier=sum(b < a for a, b in matched),
        later=sum(b > a for a, b in matched),
        median_tick_delta=median(b - a for a, b in matched) if matched else None,
    )


def redirect_summary(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Count each redirected pair once, even when later overrides differ."""
    groups: dict[tuple[bool, str, str], Counter[str]] = {}
    for pair in pairs:
        row = pair["extended"]
        context = row["first_redirect"]
        if context is None:
            continue
        early = not row["opens"] or row["key_changes"][0] < row["opens"][0]
        group = groups.setdefault((early, context["change"], context["momentum"]), Counter())
        group["episodes"] += 1
        before = pair["baseline"]["outcome"] == "escaped"
        after = row["outcome"] == "escaped"
        group["gained"] += int(after and not before)
        group["lost"] += int(before and not after)
    return [
        dict(before_first_open=early, change=change, momentum=momentum, **counts)
        for (early, change, momentum), counts in sorted(groups.items())
    ]


def detour_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Match the next door by ordinal and condition escape time on two successes."""
    pickup_delays: list[int] = []
    drink_delays: list[int] = []
    door_deltas = []
    escape_deltas = []
    redirected = baseline_doors = extended_doors = gained = lost = 0
    for pair in pairs:
        a, b = pair["baseline"], pair["extended"]
        if not b["detour_ticks"]:
            continue
        redirected += 1
        first = b["detour_ticks"][0]
        for event_name, delays in (("water_pickups", pickup_delays), ("drinks", drink_delays)):
            event = next((tick for tick in b[event_name] if tick > first), None)
            if event is not None:
                delays.append(event - first)
        prior = [tick for tick in b["opens"] if tick < first]
        if prior != [tick for tick in a["opens"] if tick < first]:
            raise ValueError("door history differs before detour")
        index = len(prior)
        baseline_doors += int(len(a["opens"]) > index)
        extended_doors += int(len(b["opens"]) > index)
        if min(len(a["opens"]), len(b["opens"])) > index:
            door_deltas.append(b["opens"][index] - a["opens"][index])
        before, after = a["outcome"] == "escaped", b["outcome"] == "escaped"
        gained += int(after and not before)
        lost += int(before and not after)
        if before and after:
            escape_deltas.append(b["ticks"] - a["ticks"])

    def timing(values: list[int]) -> dict[str, Any]:
        return dict(count=len(values), median_ticks=median(values) if values else None)

    return dict(
        redirected=redirected,
        pickup_delay=timing(pickup_delays),
        drink_delay=timing(drink_delays),
        next_door_delta=dict(**timing(door_deltas), baseline_reached=baseline_doors, extended_reached=extended_doors),
        escape_delta=timing(escape_deltas),
        gained=gained,
        lost=lost,
    )


def compare(
    actor: Any,
    *,
    count: int = 64,
    offset: int = 0,
    lanes: int = 32,
    refill: int | None = None,
    holdout: bool = False,
    water: bool = False,
    drink_at: int | None = None,
    pickup_only: bool = False,
    detour: bool = False,
    keys: bool = False,
    audit_routes: bool = False,
    audit_exit: bool = False,
) -> dict[str, Any]:
    if audit_exit and not holdout:
        raise ValueError("exit audit requires --holdout")
    if keys and (detour or refill is not None):
        raise ValueError("key priority cannot be combined with water detours or a free refill")
    if detour and not water:
        raise ValueError("detours require --water")
    if drink_at is not None or pickup_only:
        if not water:
            raise ValueError("drink timing and pickup-only require --water")
        if drink_at is not None and (pickup_only or not 0 <= drink_at <= 80):
            raise ValueError("choose pickup-only or a drink threshold of 0..80")
    if water and drink_at is None and not pickup_only:
        drink_at = 80
    if water and refill is not None:
        raise ValueError("choose either water actions or a free refill")
    if refill is None and not water and not keys:
        refill = 50
    if refill is not None and not 1 <= refill <= 99:
        raise ValueError("use a refill of 1..99 units")
    pairs = []
    levels = {}
    for level in HOLDOUTS if holdout else LEVELS:
        arms = [
            run_arm(
                actor,
                level,
                count,
                offset,
                lanes,
                0,
                water=detour or (keys and water),
                drink_at=drink_at,
                audit_routes=audit_routes,
                audit_exit=audit_exit,
            ),
            run_arm(
                actor,
                level,
                count,
                offset,
                lanes,
                refill or 0,
                water=water,
                drink_at=drink_at,
                detour=detour,
                keys=keys,
                audit_routes=audit_routes,
                audit_exit=audit_exit,
            ),
        ]
        subset = []
        for baseline, extended in zip(*arms, strict=True):
            # Check the shared decisions before the first intervention. Catch any
            # pre-treatment divergence instead of silently treating it as an effect.
            a, b = baseline.pop("trace"), extended.pop("trace")
            if water or keys:
                field_name = "key_changes" if keys else "detour_ticks" if detour else "water_ticks"
                interventions = extended[field_name]
                first = interventions[0] - 1 if interventions else len(b)
                if a[:first] != b[:first] or (not interventions and a != b):
                    raise ValueError(f"pre-intervention divergence at {level} seed {baseline['seed']}")
            elif a[:100] != b[:100] or (min(len(a), len(b)) < 100 and baseline != extended):
                raise ValueError(f"pre-refill divergence at {level} seed {baseline['seed']}")
            subset.append(dict(level=level, baseline=baseline, extended=extended))
        pairs.extend(subset)
        levels[level] = rp.paired_summary(subset, "baseline", "extended")
    return dict(
        count=count,
        offset=offset,
        lanes=lanes,
        refill=refill,
        refill_tick=100 if refill is not None else None,
        keys=keys,
        water_actions=water,
        drink_at=drink_at,
        pickup_only=pickup_only,
        detour=detour,
        levels=levels,
        summary=rp.paired_summary(pairs, "baseline", "extended"),
        milestones=dict(first_key=milestone(pairs, "pickups", 0), second_door=milestone(pairs, "opens", 1)),
        baseline=summarize([p["baseline"] for p in pairs]),
        extended=summarize([p["extended"] for p in pairs]),
        pairs=pairs,
        **({"exit_visibility": {arm: exit_summary([p[arm] for p in pairs]) for arm in ("baseline", "extended")}} if audit_exit else {}),
        **({"routes": route_summary(pairs)} if audit_routes else {}),
        **({"detour_outcomes": detour_summary(pairs)} if detour else {}),
        **({"redirects": redirect_summary(pairs)} if keys else {}),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    for key, value in (("count", 64), ("offset", 0), ("lanes", 32)):
        parser.add_argument("--" + key, type=int, default=value)
    intervention = parser.add_mutually_exclusive_group()
    intervention.add_argument("--refill", type=int)
    intervention.add_argument("--water", action="store_true", help="pick up water underfoot and drink at 80 hydration or below by default")
    parser.add_argument(
        "--detour", action="store_true", help="with --water, compare up to three moves toward adjacent water against on-path collection"
    )
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--drink-at", type=int, help="with --water, drink at or below this hydration (0..80)")
    timing.add_argument("--pickup-only", action="store_true", help="with --water, collect the flask without drinking")
    parser.add_argument("--keys", action="store_true", help="prioritize adjacent visible keys, keeping any on-path water rule in both arms")
    parser.add_argument("--audit-routes", action="store_true", help="measure crossings and backtracking from each key to the next door")
    parser.add_argument("--audit-exit", action="store_true", help="with --holdout, split exit key visibility from collection")
    parser.add_argument("--holdout", action="store_true")
    args = vars(parser.parse_args())
    path = args.pop("path")
    try:
        _torch().set_num_threads(1)
        report = compare(rp.load(path), **args)
        print(json.dumps(dict(actor_sha256=digest(path), **report), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
