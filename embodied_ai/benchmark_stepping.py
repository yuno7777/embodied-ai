"""Compare serial and Rayon physics stepping with identical wide worlds and actions."""

import argparse
import json
import os
from statistics import median
from time import perf_counter_ns

import numpy as np

from embodied_ai.imitation import DIM, environment


def measure(lanes: int, ticks: int, repeats: int, *, movement: bool = False) -> dict[str, object]:
    if not 1 <= lanes <= 512 or not 1 <= ticks <= 100 or repeats < 2:
        raise ValueError("use 1..512 lanes, 1..100 ticks and at least two repeats")
    env = environment("wide", lanes=lanes)
    actions = np.full((ticks, lanes), 5, dtype=np.int64)
    indices = list(range(lanes))
    states: list[tuple[int, list[int]]] = [(8000 + i, []) for i in indices]

    # Check every observation before timing. This also warms up both paths.
    rows = env.reset(indices, states)
    reference = []
    for tick, slots in enumerate(actions):
        if movement:
            # Hold each cardinal direction for four ticks. Wait when masked.
            direction = (tick // 4) % 4
            slots[rows[:, DIM + direction] > 0] = direction
        rows = env.step(slots, parallel=False)
        reference.append(rows)
    env.reset(indices, states)
    for expected, slots in zip(reference, actions, strict=True):
        np.testing.assert_array_equal(env.step(slots, parallel=True), expected)
    del reference

    serial: list[int] = []
    parallel: list[int] = []
    for i in range(repeats):
        for use_pool in (True, False) if i % 2 else (False, True):
            env.reset(indices, states)
            start = perf_counter_ns()
            for slots in actions:
                env.step(slots, parallel=use_pool)
            elapsed = perf_counter_ns() - start
            (parallel if use_pool else serial).append(elapsed)
    ratios = [a / b for a, b in zip(serial, parallel, strict=True)]
    return dict(
        lanes=lanes,
        ticks=ticks,
        movement_actions=int(np.count_nonzero(actions != 5)),
        rayon_num_threads=os.getenv("RAYON_NUM_THREADS"),
        serial_ns=serial,
        parallel_ns=parallel,
        median_speedup=median(ratios),
        parallel_wins=sum(x > 1 for x in ratios),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lanes", nargs="+", type=int, default=[8, 16, 32, 64, 128])
    parser.add_argument("--ticks", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--movement", action="store_true", help="replay masked cardinal moves instead of waiting")
    args = parser.parse_args()
    try:
        for lanes in args.lanes:
            print(json.dumps(measure(lanes, args.ticks, args.repeats, movement=args.movement)), flush=True)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
