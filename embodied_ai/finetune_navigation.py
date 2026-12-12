"""On-policy fine-tuning from a navigation checkpoint with a fresh PPO optimizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

from .curriculum import CurriculumScheduler, CurriculumTier
from .fast_env import FastEmbodiedEnv
from .navigation import NavigationMap
from .torch_policies import CNNGRUPPOConfig, build_cnn_gru_ppo, train_cnn_gru_ppo
from .train_native import _save, _torch
from .train_navigation import FORMAT, challenge


class SpatialWorld(FastEmbodiedEnv):
    """Adapt normal public observations to the spatial PPO interface."""

    def _inputs(self) -> dict[str, Any]:
        grid, scalars, mask = self.memory.features(self.obs)
        return dict(grid=grid, scalars=scalars, action_mask=mask)

    def reset(self, *, seed: int = 42, options: dict[str, Any] | None = None) -> tuple[dict, dict]:
        if not 0 <= seed < 8000:
            raise ValueError("PPO requires training seeds")
        self.obs, info = super().reset(seed=seed, options=options)
        self.memory = NavigationMap()
        self.memory.observe(self.obs)
        return self._inputs(), info

    def step(self, action: Any) -> tuple[dict, float, bool, bool, dict]:
        slot = int(action["action"])
        self.obs, reward, term, trunc, info = super().step(self.memory.action(self.obs, slot))
        self.memory.observe(self.obs, slot)
        # Match the value scale used for demonstration training.
        return self._inputs(), reward / 100, term, trunc, info


LEVELS = ("default", "service", "vault", "cycling")


class ProgressiveWorld:
    """Switch Rust generator configurations only between episodes."""

    def __init__(self, scheduler: CurriculumScheduler):
        self.scheduler = scheduler
        self.world: SpatialWorld | None = None
        self.level = ""

    def __enter__(self) -> ProgressiveWorld:
        return self

    def __exit__(self, *_args: Any) -> None:
        if self.world:
            self.world.close()

    def reset(self, *, seed: int) -> tuple[dict, dict]:
        level = self.scheduler.current_tier.name
        if self.world is None or self.level != level:
            if self.world:
                self.world.close()
            self.world = SpatialWorld(generator_config=challenge(level))
            self.level = level
        return self.world.reset(seed=seed)

    def step(self, action: Any) -> tuple[dict, float, bool, bool, dict]:
        if self.world is None:
            raise RuntimeError("reset first")
        return self.world.step(action)


def finetune(
    checkpoint: Path,
    output: Path,
    *,
    level: str = "vault",
    start: int = 1000,
    episodes: int = 64,
    lr: float = 1e-5,
    device: str = "cpu",
    dashboard: bool = False,
) -> dict[str, Any]:
    if checkpoint.resolve() == output.resolve():
        raise ValueError("keep the original checkpoint separate")
    if not 0 <= start < start + episodes <= 8000 or not 0 < lr <= 1:
        raise ValueError("invalid training seed range or learning rate")
    torch = _torch()
    torch.manual_seed(start)
    parent = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if parent.get("format") != FORMAT:
        raise ValueError("expected a navigation checkpoint")
    cfg = CNNGRUPPOConfig(**{**parent["config"], "device": device, "learning_rate": lr})
    bundle = build_cnn_gru_ppo(cfg)
    bundle.model.load_state_dict(parent["model"])
    progress = Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        "{task.completed}/{task.total}",
        TextColumn("{task.fields[stats]}"),
        TimeRemainingColumn(),
        console=Console(stderr=True),
    )
    task = progress.add_task(level, total=episodes, stats="starting")
    start_time = time.monotonic()
    escapes = 0
    tiers = LEVELS if level == "auto" else (level,)
    scheduler = CurriculumScheduler([CurriculumTier(name, challenge(name) or {}, 0.8, 10) for name in tiers], window_size=10)
    stages: list[dict[str, Any]] = []

    def report(steps: int, loss: float, reason: str | None) -> None:
        nonlocal escapes
        escaped = reason == "escaped"
        escapes += int(escaped)
        name = scheduler.current_tier.name
        if not stages or stages[-1]["level"] != name:
            stages.append(dict(level=name, episodes=0, escapes=0))
        stages[-1]["episodes"] += 1
        stages[-1]["escapes"] += int(escaped)
        scheduler.record_outcome(escaped=escaped)
        if dashboard:
            rate = steps / max(time.monotonic() - start_time, 1e-6)
            progress.update(task, description=name, advance=1, stats=f"{escapes} escaped | loss {loss:.4f} | {rate:.0f} steps/s")

    with progress if dashboard else nullcontext():
        metrics = train_cnn_gru_ppo(
            lambda: ProgressiveWorld(scheduler),
            bundle,
            list(range(start, start + episodes)),
            max_steps=400,
            discount=0.99,
            update_epochs=3,
            on_episode=report,
        )
    metrics["training_escapes"] = escapes
    if not math.isfinite(metrics["mean_loss"]) or not all(torch.isfinite(p).all() for p in bundle.model.parameters()):
        raise FloatingPointError("non-finite update, checkpoint was not saved")
    run = dict(
        parent_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        level=level,
        stages=stages,
        start=start,
        episodes=episodes,
        lr=lr,
        device=str(bundle.device),
        **metrics,
    )
    parent.update(model=bundle.model.state_dict(), optimizer=bundle.optimizer.state_dict(), finetuning=[*parent.get("finetuning", []), run])
    _save(output, parent)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--level", choices=(*LEVELS, "auto"), default="vault")
    parser.add_argument("--dashboard", action="store_true", help="show live training stats on stderr")
    parser.add_argument("--start", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    if "OMP_NUM_THREADS" not in os.environ:
        _torch().set_num_threads(1)
    print(json.dumps(finetune(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
