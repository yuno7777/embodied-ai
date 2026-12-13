"""Benchmark candidate training batches with the same seed and environment budget."""

import argparse
import gc
import json
import statistics
from typing import Any

from .train_native import TrainConfig, _torch, train


def measure(cfg: TrainConfig, steps: int, repeats: int) -> dict[str, Any]:
    unit = cfg.envs * (cfg.horizon if cfg.algorithm == "ppo" else 1)
    if steps % unit or steps < unit:
        raise ValueError(f"steps must be a positive multiple of {unit}")
    if cfg.algorithm == "ppo" and cfg.batch > unit:
        raise ValueError(f"PPO batch cannot exceed the rollout size ({unit})")
    if cfg.algorithm == "dqn" and steps - unit < cfg.batch:
        raise ValueError("increase steps to allow at least one DQN update per candidate")
    # Discard startup and kernel initialization. Each timed run starts from the same seed.
    train(cfg, unit if cfg.algorithm == "ppo" else ((cfg.batch + unit - 1) // unit + 1) * unit)
    runs = [train(cfg, steps) for _ in range(repeats)]
    return {
        "batch": cfg.batch,
        "median_steps_per_sec": statistics.median(r["steps_per_sec"] for r in runs),
        "peak_vram_mib": max(r["peak_vram_mib"] for r in runs),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=("dqn", "ppo"))
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"), default="auto")
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=8192)
    parser.add_argument("--batches", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.threads, args.repeats, *args.batches) < 1:
        parser.error("threads, repeats and batch sizes must be positive")
    try:
        torch = _torch()
        torch.set_num_threads(args.threads)
        results = []
        skipped = []
        for batch in dict.fromkeys(args.batches):
            cfg = TrainConfig(
                algorithm=args.algorithm,
                envs=args.envs,
                device=args.device,
                amp=args.amp,
                batch=batch,
                seed=args.seed,
                physics=args.physics,
            )
            try:
                results.append(measure(cfg, args.steps, args.repeats))
            except torch.cuda.OutOfMemoryError:
                if args.device == "cpu" or not torch.cuda.is_available():
                    raise
                skipped.append(batch)
            # Leave the exception handler before collecting the failed trainer.
            if batch in skipped:
                gc.collect()
                torch.cuda.empty_cache()
        if not results:
            parser.error("all candidate batches exhausted GPU memory")
        best = max(results, key=lambda row: row["median_steps_per_sec"])
        report = dict(
            settings=vars(args),
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name() if best["runs"][0]["device"] == "cuda" else None,
            fastest_batch=best["batch"],
            out_of_memory=skipped,
            results=results,
        )
        print(json.dumps(report, indent=2))
    except (RuntimeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
