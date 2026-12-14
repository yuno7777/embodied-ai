"""Check action parity and time recurrent evaluation or grouped search."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns
from typing import Any

from . import recurrent_physics as rp
from .train_native import _torch

SURVIVAL_MODES = ("standard", "keys", "water", "keys-water", "detour")


def benchmark(
    path: Path, count: int, lanes: int, repeats: int, device: str, *, survival: str | None = None, search_model: Path | None = None
) -> dict[str, Any]:
    if survival is not None and survival not in SURVIVAL_MODES:
        raise ValueError("unknown survival mode")
    levels = rp.LEVELS if survival is None else rp.HOLDOUTS
    if repeats < 1:
        raise ValueError("use at least one timed repeat")
    torch = _torch()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if search_model is not None:
        from . import latent_dynamics as ld

        if survival:
            raise ValueError("choose search or survival")
        device = ld.search_device(device, True)
        baseline, reference_model = ld.load(path, search_model)
        candidate, grouped_model = ld.load(path, search_model)
    else:
        baseline = rp.load(path)
        candidate = rp.load(path)

    def run(batched: bool, trace: bool = False) -> list[dict[str, Any]]:
        if search_model is not None:
            searches = []
            for level in levels:
                rows = ld.batch_rollout(
                    candidate if batched else baseline,
                    grouped_model if batched else reference_model,
                    level,
                    count,
                    "validation",
                    0,
                    lanes,
                    4,
                    4,
                    0.8,
                    trace=True,
                    group_search=batched,
                    device=device if batched else "cpu",
                )
                searches.append(dict(level=level, episodes=rows, escapes=sum(r["outcome"] == "escaped" for r in rows)))
            return searches
        if survival is not None:
            from .survival import run_arm

            reports = []
            for level in levels:
                rows = run_arm(
                    candidate if batched else baseline,
                    level,
                    count,
                    0,
                    lanes if batched else 1,
                    0,
                    water=survival in ("water", "keys-water", "detour"),
                    keys=survival in ("keys", "keys-water"),
                    detour=survival == "detour",
                    device=device if batched else "cpu",
                )
                reports.append(dict(level=level, episodes=rows, escapes=sum(r["outcome"] == "escaped" for r in rows)))
            return reports
        return [
            rp.evaluate(
                candidate if batched else baseline,
                level,
                count,
                lanes=lanes if batched else 1,
                device=device if batched else "cpu",
                trace=trace,
            )
            for level in levels
        ]

    # The full warmup is also an action-by-action regression check.
    reference = run(False, True)
    if reference != run(True, True):
        if search_model is not None:
            raise ValueError("grouped search differs from per-lane CPU search")
        raise ValueError("batched actions or outcomes differ from the single-lane CPU reference")
    ticks = sum(row["ticks"] for result in reference for row in result["episodes"])
    # Survival and grouped search record full action traces. Keep
    # checking it on timed runs without including comparisons in the timer.
    if survival is None and search_model is None:
        for result in reference:
            for row in result["episodes"]:
                del row["trace"]
    modes = ("scalar", "batched") if search_model is None else ("per_lane", "grouped")
    times: dict[str, list[float]] = {name: [] for name in modes}
    for i in range(repeats):
        for name in modes if i % 2 == 0 else reversed(modes):
            start = perf_counter()
            results = run(name == modes[1])
            elapsed = perf_counter() - start
            if results != reference:
                raise ValueError("evaluation changed between repeats")
            times[name].append(elapsed)
    rates = {name: ticks / median(values) for name, values in times.items()}
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    metadata = {}
    if search_model is not None:
        metadata["search"] = dict(
            model_sha256=ld.digest(search_model),
            patience=4,
            horizon=4,
            min_confidence=0.8,
            searches=sum(row["searches"] for result in reference for row in result["episodes"]),
        )
    return dict(
        **metadata,
        platform=platform.platform(),
        python=platform.python_version(),
        torch_version=torch.__version__,
        threads=torch.get_num_threads(),
        checkpoint_sha256=digest,
        device=device,
        lanes=min(lanes, count),
        worlds=count * len(levels),
        survival=survival,
        levels=list(levels),
        ticks=ticks,
        escapes=sum(r["escapes"] for r in reference),
        seconds=times,
        ticks_per_second=rates,
        speedup=rates[modes[1]] / rates[modes[0]],
    )


def profile(path: Path, count: int, lanes: int, device: str, dynamics: Path | None = None) -> dict[str, Any]:
    """Time a separate pass so instrumentation cannot skew the throughput gate."""
    from . import latent_dynamics as ld

    def report(timers: Counter[str], start: int, ticks: int) -> dict[str, Any]:
        elapsed = perf_counter_ns() - start
        return dict(
            ticks=ticks,
            total_seconds=elapsed / 1e9,
            other_seconds=(elapsed - sum(timers.values())) / 1e9,
            stage_seconds={key: value / 1e9 for key, value in timers.items()},
        )

    actor = rp.load(path)
    timers: Counter[str] = Counter()
    start = perf_counter_ns()
    ticks = 0
    for level in rp.LEVELS:
        evaluation = rp.evaluate(actor, level, count, lanes=lanes, device=device, timings=timers)
        ticks += sum(row["ticks"] for row in evaluation["episodes"])
    result: dict[str, Any] = {"batched": report(timers, start, ticks)}
    if dynamics is not None:
        actor, model = ld.load(path, dynamics)
        timers = Counter(planning=0)
        ticks = searches = 0
        start = perf_counter_ns()
        for level in rp.LEVELS:
            env = rp.environment(level)
            for seed in range(8000, 8000 + count):
                row = ld.rollout(actor, model, env, seed, 4, 12, 0.8, timings=timers)
                ticks += row["ticks"]
                searches += row["searches"]
        result["adaptive_cpu"] = dict(**report(timers, start, ticks), searches=searches, model_sha256=ld.digest(dynamics))
    if platform.system() in ("Linux", "Darwin"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["process_peak_rss_bytes"] = rss * (1024 if platform.system() == "Linux" else 1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--lanes", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    parser.add_argument("--min-speedup", type=float, default=0.0)
    parser.add_argument("--survival", choices=SURVIVAL_MODES, help="time a survival controller on larger validation layouts")
    parser.add_argument("--search-model", type=Path, help="compare CPU per-lane and grouped search on the same lanes")
    parser.add_argument("--profile", action="store_true", help="measure stage costs in a separate pass")
    parser.add_argument("--dynamics", type=Path, help="also profile adaptive CPU search using this dynamics checkpoint")
    args = vars(parser.parse_args())
    dynamics = args.pop("dynamics")
    profiling = args.pop("profile") or dynamics is not None
    if profiling and (args["survival"] is not None or args["search_model"] is not None):
        parser.error("stage profiling only supports the standard recurrent benchmark")
    threshold = args.pop("min_speedup")
    if not math.isfinite(threshold) or threshold < 0:
        parser.error("use a finite nonnegative speedup threshold")
    try:
        _torch().set_num_threads(1)
        report = benchmark(**args)
        if profiling:
            report["profile"] = profile(args["path"], args["count"], args["lanes"], report["device"], dynamics)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if report["speedup"] < threshold:
        parser.exit(1, "batched speedup fell below the configured threshold\n")


if __name__ == "__main__":
    main()
