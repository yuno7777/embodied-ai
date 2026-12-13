"""Evaluate frozen policies on identical validation or test worlds, without training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import evaluate_policy
from .fast_env import FastEmbodiedEnv
from .navigation import ENCODER, NavigationMap
from .observation_encoder import NUM_DISCRETE_ACTIONS, discrete_action_mask, resolve_discrete_action
from .providers import ScriptedProvider
from .schemas import ActionRequest
from .torch_policies import CNNGRUPPOConfig, build_cnn_gru_ppo
from .train_native import Learner, TrainConfig, _masked, _torch
from .train_navigation import FORMAT, challenge


class MaskedRandom:
    name = "masked_random"

    def __init__(self) -> None:
        self.rng = np.random.default_rng(42)

    def act(self, obs: dict[str, Any]) -> ActionRequest:
        return resolve_discrete_action(obs, int(self.rng.choice(np.flatnonzero(discrete_action_mask(obs)))))


class FrozenMLP:
    """Load just the weights from a train_native checkpoint, always on CPU."""

    def __init__(self, saved: dict[str, Any]):
        if saved["config"].get("physics"):
            raise ValueError("use embodied evaluate-native for physics checkpoints")
        self.name = saved["config"]["algorithm"]
        learner = Learner(TrainConfig(algorithm=self.name, envs=1, capacity=1, device="cpu"))
        self.model = learner.model.eval()
        self.model.load_state_dict(saved["model"])

    def act(self, obs: dict[str, Any]) -> ActionRequest:
        torch = _torch()
        with torch.inference_mode():
            q = self.model(torch.from_numpy(ENCODER.encode(obs)))[:NUM_DISCRETE_ACTIONS]
            slot = _masked(q, torch.from_numpy(discrete_action_mask(obs))).argmax().item()
        return resolve_discrete_action(obs, slot)


class Navigator:
    """Isolate learned, map-only, and combined decisions on the same sensors."""

    def __init__(self, name: str, model: Any = None):
        if name not in ("map", "recurrent", "hybrid", "recovery") or (name != "map" and model is None):
            raise ValueError("expected map or a trained recurrent/hybrid policy")
        self.name = name
        self.model = model
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        # Seeds are only for the environment. Never feed them into the policy.
        self.memory = NavigationMap()
        self.previous: int | None = None
        self.hidden: Any = None
        self.positions: list[tuple[int, int]] = []
        self.rescue_steps = 0
        self.interventions = 0
        self.stalled = 0

    def act(self, obs: dict[str, Any]) -> ActionRequest:
        known = len(self.memory.seen)
        self.memory.observe(obs, self.previous)
        self.stalled = self.stalled + 1 if len(self.memory.seen) == known and self.previous not in (6, 7) else 0
        if self.name == "map":
            slot = self.memory.plan(obs)
        else:
            torch = _torch()
            grid, scalars, mask = self.memory.features(obs)
            with torch.inference_mode():
                logits, _, self.hidden, predictions = self.model.predict(
                    torch.from_numpy(grid)[None, None],
                    torch.from_numpy(scalars)[None, None],
                    self.hidden,
                    torch.from_numpy(mask)[None, None],
                )
                if self.name in ("recurrent", "recovery"):
                    slot = int(logits.argmax().item())
                    if self.name == "recovery":
                        self.positions = [*self.positions[-5:], self.memory.pose]
                        if (
                            not self.rescue_steps
                            and slot not in (6, 7)
                            and (self.stalled >= 12 or (len(self.positions) == 6 and len(set(self.positions)) <= 2))
                        ):
                            self.stalled = 0
                            self.rescue_steps = 8
                            self.positions.clear()
                            self.interventions += 1
                        if self.rescue_steps:
                            slot = self.memory.plan(obs, mask=mask)
                            self.rescue_steps -= 1
                else:
                    # Prefer routes with higher predicted reward and room to maneuver.
                    # Keep this correction bounded so it cannot override an interaction.
                    outcome = predictions[0, 0]
                    mobility = outcome[:, 1:5].sigmoid().mean(1)
                    scores = logits[0, 0].softmax(-1) + outcome[:, 0].clamp(-1, 1) + mobility
                    slot = self.memory.plan(obs, scores.numpy(), mask=mask)
        self.previous = slot
        return self.memory.action(obs, slot)


def fingerprint(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate_navigation(
    checkpoint: Path, *, native: list[Path] | None = None, partition: str = "validation", count: int = 64, level: str = "default"
) -> dict[str, Any]:
    if partition not in ("validation", "test") or not 1 <= count <= 1000:
        raise ValueError("use 1 to 1000 worlds within one held-out partition")
    start = 8000 if partition == "validation" else 9000
    seeds = list(range(start, start + count))
    torch = _torch()
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved.get("format") != FORMAT:
        raise ValueError("expected a navigation checkpoint")
    model = build_cnn_gru_ppo(CNNGRUPPOConfig(**{**saved["config"], "device": "cpu"})).model.eval()
    model.load_state_dict(saved["model"])
    policies: list[Any] = [
        MaskedRandom(),
        ScriptedProvider(),
        Navigator("map"),
        Navigator("recurrent", model),
        Navigator("hybrid", model),
        Navigator("recovery", model),
    ]
    hashes = {"navigation": fingerprint(checkpoint)}
    for path in native or []:
        mlp = FrozenMLP(torch.load(path, weights_only=True, map_location="cpu"))
        if mlp.name in hashes:
            raise ValueError("provide at most one checkpoint per native algorithm")
        hashes[mlp.name] = fingerprint(path)
        policies.append(mlp)
    factory = partial(FastEmbodiedEnv, generator_config=challenge(level))
    results = {p.name: evaluate_policy(factory, p, seeds, max_steps=400) for p in policies}
    return dict(
        level=level,
        generator=challenge(level),
        partition=partition,
        observation_mode="normal",
        checkpoint_sha256=hashes,
        training=saved["history"],
        finetuning=saved.get("finetuning", []),
        results=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--native", action="append", type=Path, help="optional native DQN or PPO checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--level", choices=("default", "service", "vault", "cycling"), default="default")
    parser.add_argument("--count", type=int, default=64)
    args = vars(parser.parse_args())
    path = args.pop("output")
    if path.resolve() in {p.resolve() for p in [args["checkpoint"], *(args["native"] or [])]}:
        parser.error("report must be separate from checkpoints")
    try:
        if "OMP_NUM_THREADS" not in os.environ:
            _torch().set_num_threads(1)
        report = evaluate_navigation(**args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in report["results"].items():
        print(
            f"{name:16} escaped {row['terminal_reasons'].get('escaped', 0):4}/{row['episodes']}  "
            f"wait {row['wait_rate']:6.1%}  return {row['mean_episode_return']:8.2f}  steps {row['mean_episode_length']:6.1f}"
        )


if __name__ == "__main__":
    main()
