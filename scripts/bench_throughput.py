"""Throughput benchmark comparing HTTP EmbodiedEnv, VecEmbodiedEnv, and native PyO3 sim_py."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from embodied_ai.environment import EmbodiedEnv, EmbodiedEnvConfig
from embodied_ai.fast_env import FastEmbodiedEnv, FastVecEnv, has_sim_py
from embodied_ai.schemas import ActionRequest
from embodied_ai.vec_env import VecEmbodiedEnv


def bench_single(env: EmbodiedEnv | FastEmbodiedEnv, total_steps: int) -> dict[str, float]:
    action = ActionRequest(type="wait")
    with env:
        env.reset(seed=0)
        started = time.perf_counter()
        resets = 1
        for step in range(total_steps):
            _, _, term, trunc, _ = env.step(action)
            if term or trunc:
                env.reset(seed=resets)
                resets += 1
        elapsed = max(time.perf_counter() - started, 1e-9)
    return {"steps": float(total_steps), "elapsed_s": round(elapsed, 4), "steps_per_sec": round(total_steps / elapsed, 2)}


def bench_vec(vec: VecEmbodiedEnv | FastVecEnv, num_envs: int, total_steps: int) -> dict[str, float]:
    actions: list[ActionRequest | dict[str, object]] = [ActionRequest(type="wait")] * num_envs
    ticks = max(1, total_steps // num_envs)
    with vec:
        vec.reset_all(seeds=list(range(num_envs)))
        started = time.perf_counter()
        for _ in range(ticks):
            vec.step_all(actions)
        elapsed = max(time.perf_counter() - started, 1e-9)
    executed = ticks * num_envs
    return {"steps": float(executed), "num_envs": float(num_envs), "elapsed_s": round(elapsed, 4), "steps_per_sec": round(executed / elapsed, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Embodied Worlds environment throughput.")
    parser.add_argument("--server-url", default="http://127.0.0.1:8080")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--skip-http", action="store_true")
    args = parser.parse_args()

    results: dict[str, object] = {"sim_py_available": has_sim_py()}
    if not args.skip_http:
        cfg = EmbodiedEnvConfig(server_url=args.server_url)
        results["http_single"] = bench_single(EmbodiedEnv(cfg), args.steps)
        results["http_vec"] = bench_vec(VecEmbodiedEnv(lambda: EmbodiedEnv(cfg), num_envs=args.num_envs), args.num_envs, args.steps)
    if has_sim_py():
        results["native_single"] = bench_single(FastEmbodiedEnv(), args.steps * 10)
        results["native_vec"] = bench_vec(FastVecEnv(num_envs=args.num_envs), args.num_envs, args.steps * 10)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
