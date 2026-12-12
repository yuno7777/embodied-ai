"""Fixed workloads for comparing checkouts. Run from the root with Python -m scripts.benchmark_runtime."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from embodied_ai.datasets import export_jsonl
from embodied_ai.observation_encoder import ObservationEncoder, discrete_action_mask, resolve_discrete_action
from embodied_ai.providers import ScriptedProvider
from embodied_ai.replay_buffer import ReplayBuffer
from embodied_ai.runner import run_remote
from embodied_ai.world_model import LinearWorldModel, MPCWorldModelPlanner


def median_ms(fn: Callable, iterations: int, repeats: int) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append(1000 * (time.perf_counter() - start) / iterations)
    return statistics.median(samples)


def benchmark(repeats: int, server_url: str | None) -> dict[str, float]:
    rng = np.random.default_rng(7)
    encoder = ObservationEncoder()
    obs = {
        "agent": {"health": 97, "energy": 80, "hydration": 75, "inventory": ["key"]},
        "allowed_action_types": ["move", "wait", "inspect", "open", "pickup", "use_item"],
        "visible_cells": [
            {"relative_position": {"x": x, "y": y}, "terrain": "floor", "entities": [{"type": "item", "id": "food"}] if x == y == 0 else []}
            for x in range(-3, 4)
            for y in range(-3, 4)
        ],
    }
    dim = encoder.feature_dim
    model = LinearWorldModel(dim)
    states = rng.random((64, dim), dtype=np.float32)
    actions = rng.integers(9, size=64)
    rewards = rng.standard_normal(64)
    buffer = ReplayBuffer(4096, dim, 9)
    for i in range(buffer.capacity):
        buffer.add(states[i % 64], i % 9, 1, states[(i + 1) % 64], False)

    def fit():
        return model.fit(states, actions, states[::-1], rewards)

    def perception():
        encoder.encode(obs)
        discrete_action_mask(obs)
        resolve_discrete_action(obs, 2)

    planner = MPCWorldModelPlanner(model, encoder=encoder, seed=42)
    results = {
        "fit_64_ms": median_ms(fit, 3, repeats),
        "mpc_decision_ms": median_ms(lambda: planner.decide(obs), 10, repeats),
        "perception_ms": median_ms(perception, 500, repeats),
        "sample_128_ms": median_ms(lambda: buffer.sample(128, rng), 300, repeats),
    }
    if server_url:

        def episode():
            result = run_remote(ScriptedProvider(), 42, base_url=server_url, scenario_id="survival_room")
            if result.terminal_reason != "escaped" or result.steps != 25:
                raise RuntimeError(f"Unexpected rollout: {result.terminal_reason} at {result.steps}")
            return result.records

        results["episode_25_ms"] = median_ms(episode, 1, repeats)
        rows = episode() * 10
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory.jsonl"
            results["export_250_ms"] = median_ms(lambda: export_jsonl(rows, path), 1, repeats)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", help="Also run scripted episodes against a disposable server")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(benchmark(args.repeats, args.server_url), indent=2))
