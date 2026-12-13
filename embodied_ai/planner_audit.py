"""Audit public planner demonstrations or compare a frozen GRU on validation worlds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from . import recurrent_physics as rp
from .latent_dynamics import digest
from .navigation import NavigationMap
from .train_native import _torch


def rollout(env: Any, seed: int) -> dict[str, Any]:
    """Use the teacher's normal observations and read event evidence only at termination."""
    teacher = NavigationMap()
    row = env.reset([0], [(seed, [])])[0]
    trace: list[int] = []
    while True:
        obs = json.loads(env.public_observation(0))
        teacher.observe(obs)
        action = teacher.plan(obs)
        if not 0 <= action < rp.ACTIONS or not row[rp.DIM + action]:
            raise RuntimeError(f"invalid planner action {action} at seed {seed}, tick {len(trace) + 1}")
        trace.append(action)
        row = env.step(np.array([action], dtype=np.int64))[0]
        if row[-2] or row[-1]:
            break
    events = env.survival_events(0)
    return dict(
        seed=seed,
        outcome=env.terminal_reasons()[0],
        ticks=len(trace),
        trace=trace,
        pickups=[t for kind, t in events if kind == "ItemPickedUp"],
        opens=[t for kind, t in events if kind == "DoorOpened"],
        dehydration_ticks=sum(kind == "DehydrationDamage" for kind, _ in events),
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = [r for r in rows if r["outcome"] != "escaped"]
    second = [r for r in rows if len(r["opens"]) >= 2]
    third = [r for r in second if len(r["pickups"]) >= 3 and r["pickups"][2] > r["opens"][1]]
    escaped = [r for r in third if r["outcome"] == "escaped"]
    return dict(
        episodes=len(rows),
        steps=sum(r["ticks"] for r in rows),
        outcomes=dict(Counter(r["outcome"] for r in rows)),
        second_open=dict(count=len(second), median_tick=median(r["opens"][1] for r in second) if second else None),
        third_pickup_after_second=dict(
            count=len(third), median_ticks=median(r["pickups"][2] - r["opens"][1] for r in third) if third else None
        ),
        escape_after_third=dict(
            count=len(escaped), median_ticks=median(r["ticks"] - r["pickups"][2] for r in escaped) if escaped else None
        ),
        failed_steps=sum(r["ticks"] for r in failures),
        failures_with_dehydration=sum(r["dehydration_ticks"] > 0 for r in failures),
        failure_stage=dict(Counter(f"{len(r['pickups'])} pickups, {len(r['opens'])} doors" for r in failures)),
    )


def audit(*, count: int = 64, offset: int = 0, training: bool = False, holdout: bool = False, actor: Any = None) -> dict[str, Any]:
    if training and (holdout or actor is not None):
        raise ValueError("training audit is limited to familiar demonstrations without an actor")
    limit = 8000 if training else 1000
    if offset < 0 or count < 1 or offset + count > limit:
        raise ValueError("select a nonempty range inside the requested partition")
    start = offset if training else 8000 + offset
    levels = {}
    pairs = []
    for level in rp.HOLDOUTS if holdout else rp.LEVELS:
        env = rp.environment(level)
        rows = []
        for seed in range(start, start + count):
            row = rollout(env, seed)
            del row["trace"]
            rows.append(row)
        result: dict[str, Any] = dict(planner=summarize(rows), episodes=rows)
        if actor is not None:
            policy = rp.evaluate(actor, level, count, offset=offset, lanes=32, survival_refill=0)["episodes"]
            subset = [dict(planner=a, policy=b) for a, b in zip(rows, policy, strict=True)]
            result.update(policy=summarize(policy), episodes=subset, paired=rp.paired_summary(subset, "planner", "policy"))
            pairs.extend(subset)
        levels[level] = result
    return dict(
        partition="training" if training else "validation",
        start=start,
        count=count,
        levels=levels,
        paired=rp.paired_summary(pairs, "planner", "policy") if pairs else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path)
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--offset", type=int, default=0)
    args = vars(parser.parse_args())
    path = args.pop("actor")
    try:
        if path is not None:
            _torch().set_num_threads(1)
        report = audit(actor=rp.load(path) if path is not None else None, **args)
        print(json.dumps(dict(actor_sha256=digest(path) if path is not None else None, **report), indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
