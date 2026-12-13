"""Evaluate a native grid or physics checkpoint against a map planner and masked random policy on unseen seeds."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .native_rollouts import Batch, _new_env, feature_dim
from .navigation import NavigationMap
from .train_native import ACTIONS, TrainConfig, _masked, _torch, policy_network


def _episodes(env: Any, seeds: range, dim: int, model: Any = None, *, planner: bool = False) -> dict[str, Any]:
    torch = _torch()
    episodes = []
    with torch.inference_mode():
        for seed in seeds:
            rng = np.random.default_rng(seed)
            batch = Batch.unpack(env.reset([0], [(seed, [])]), dim)
            memory = NavigationMap() if planner else None
            previous = None
            reward = 0.0
            ticks = 0
            while True:
                if memory is not None:
                    obs = json.loads(env.public_observation(0))
                    memory.observe(obs, previous)
                    slot = memory.plan(obs)
                    previous = slot
                elif model is None:
                    slot = int(rng.choice(np.flatnonzero(batch.masks[0])))
                else:
                    scores = model(torch.from_numpy(batch.features))[:, :ACTIONS]
                    slot = _masked(scores, torch.from_numpy(batch.masks)).argmax(1).item()
                batch = Batch.unpack(env.step(np.array([slot], dtype=np.int64)), dim)
                ticks += 1
                reward += float(batch.rewards[0])
                if batch.terminated[0] or batch.truncated[0]:
                    episodes.append(dict(seed=seed, ticks=ticks, reward=reward, outcome=env.terminal_reasons()[0]))
                    break
    outcomes = Counter(e["outcome"] for e in episodes)
    return dict(
        escape_rate=outcomes["escaped"] / len(seeds),
        mean_reward=mean(e["reward"] for e in episodes),
        mean_ticks=mean(e["ticks"] for e in episodes),
        outcomes=dict(outcomes),
        episodes=episodes,
    )


def evaluate(checkpoint: Path, count: int = 32, partition: str = "validation") -> dict[str, Any]:
    if partition not in ("validation", "test") or not 1 <= count <= 1000:
        raise ValueError("select validation or test with 1 to 1000 episodes")
    start = 8000 if partition == "validation" else 9000
    seeds = range(start, start + count)
    torch = _torch()
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        saved = torch.load(stream, weights_only=True, map_location="cpu")
    if not isinstance(saved, dict) or saved.get("version") != 1 or "worlds" not in saved:
        raise ValueError("expected a native training checkpoint")
    cfg = TrainConfig(**saved["config"])
    model = policy_network(cfg).eval()
    model.load_state_dict(saved["model"])
    steps = saved["steps"]
    del saved
    env = _new_env(1, "normal", cfg.physics)
    if not hasattr(env, "terminal_reasons"):
        raise RuntimeError("rebuild sim_py with python bootstrap.py --native for native evaluation")
    dim = feature_dim(cfg.physics)
    return dict(
        algorithm=cfg.algorithm,
        physics=cfg.physics,
        partition=partition,
        training_steps=steps,
        checkpoint_sha256=digest,
        greedy=_episodes(env, seeds, dim, model),
        random=_episodes(env, seeds, dim),
        planner=_episodes(env, seeds, dim, planner=True),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    try:
        _torch().set_num_threads(1)
        print(json.dumps(evaluate(args.checkpoint, args.count, args.partition), indent=2))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
