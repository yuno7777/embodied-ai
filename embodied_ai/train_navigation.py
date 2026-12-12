"""Teach a recurrent navigator from public-observation routes on training worlds."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .fast_env import FastEmbodiedEnv
from .navigation import GRID_SHAPE, SCALARS, NavigationMap
from .observation_encoder import NUM_DISCRETE_ACTIONS, discrete_action_mask
from .torch_policies import CNNGRUPPOConfig, build_cnn_gru_ppo
from .train_native import _save, _torch

STAGES = ("small", "medium", "default")
FORMAT = "navigation-v1"
# Pack each trajectory into one contiguous host buffer for a single device copy.
ROW_WIDTHS = (int(np.prod(GRID_SHAPE)), SCALARS, NUM_DISCRETE_ACTIONS, 1, 1, NUM_DISCRETE_ACTIONS)
MASK_SLICE = slice(sum(ROW_WIDTHS[:2]), sum(ROW_WIDTHS[:3]))


def challenge(level: str) -> dict[str, Any] | None:
    if level == "default":
        return None
    rooms = {"service": 3, "vault": 4, "cycling": 4}[level]
    return dict(
        generator_version=1,
        min_width=13,
        max_width=15,
        min_height=7,
        max_height=9,
        max_attempts=16,
        min_rooms=rooms,
        max_rooms=rooms,
        multi_key_chain=True,
        cycling_hazards=level == "cycling",
        hazard_kinds=["electrical", "fire", "toxic_gas"],
    )


def layout(stage: str) -> dict[str, int] | None:
    if stage == "default":
        return None
    w, h = {"small": (9, 6), "medium": (13, 9)}[stage]
    return dict(generator_version=1, min_width=9, max_width=w, min_height=6, max_height=h, max_attempts=16, min_rooms=2, max_rooms=2)


def demonstration(env: FastEmbodiedEnv, seed: int) -> tuple[np.ndarray, bool]:
    if not 0 <= seed < 8000:
        raise ValueError("demonstrations must use training seeds")
    obs, _ = env.reset(seed=seed)
    memory = NavigationMap()
    memory.observe(obs)
    rows = []
    while True:
        grid, scalars, mask = memory.features(obs)
        # Retain the original full candidate set for single-key imitation.
        # The guarded mask applies at deployment and during PPO.
        raw_mask = discrete_action_mask(obs)
        slot = memory.plan(obs, mask=mask)
        obs, reward, term, trunc, info = env.step(memory.action(obs, slot))
        rows.append(np.concatenate((grid.ravel(), scalars, raw_mask, [slot, reward]), dtype=np.float32))
        memory.observe(obs, slot)
        if term or trunc:
            break
    # Target the actual successor before reset, including the last transition.
    data = np.stack(rows)
    following = np.vstack((data[1:, MASK_SLICE], discrete_action_mask(obs)))
    return np.column_stack((data, following)), info["terminal_reason"] == "escaped"


def update(bundle: Any, episodes: list[np.ndarray]) -> float:
    """Backpropagate through whole trajectories. Each batch row starts with fresh memory."""
    torch = _torch()
    f = torch.nn.functional
    lengths = torch.tensor([len(e) for e in episodes], device=bundle.device)
    padded = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(e) for e in episodes], batch_first=True).to(bundle.device)
    valid = torch.arange(padded.shape[1], device=bundle.device)[None, :] < lengths[:, None]
    features, scalars, masks, slots, reward_column, next_masks = padded.split(ROW_WIDTHS, dim=-1)
    grids = features.reshape(*padded.shape[:2], *GRID_SHAPE)
    actions = slots.squeeze(-1)[valid].long()
    rewards = reward_column.squeeze(-1)
    successors = next_masks[valid]
    logits, values, _, predictions = bundle.model.predict(grids, scalars, None, masks)
    selected = predictions[valid][torch.arange(len(actions), device=bundle.device), actions]
    # Bound learning targets without modifying the environment rewards.
    reward_target = rewards[valid].clamp(-10, 10) / 10
    returns = rewards.flip(1).cumsum(1).flip(1)[valid] / 100
    imitation = f.cross_entropy(logits[valid], actions)
    dynamics = f.smooth_l1_loss(selected[:, 0], reward_target) + f.binary_cross_entropy_with_logits(selected[:, 1:], successors)
    loss = imitation + 0.5 * dynamics + 0.1 * f.smooth_l1_loss(values[valid], returns)
    bundle.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(bundle.model.parameters(), 1.0, error_if_nonfinite=True)
    bundle.optimizer.step()
    return float(loss.detach().item())


def train_navigation(
    checkpoint: Path, *, episodes: int = 192, epochs: int = 10, batch: int = 16, seed: int = 42, device: str = "auto", resume: bool = False
) -> list[dict[str, Any]]:
    """Run a fixed curriculum and atomically checkpoint after every completed stage."""
    if min(episodes, epochs, batch) < 1 or episodes * len(STAGES) > 8000 or seed < 0:
        raise ValueError("use positive sizes, at most 8000 training worlds total, and a nonnegative seed")
    torch = _torch()
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("unsupported device")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    torch.manual_seed(seed)
    cfg = CNNGRUPPOConfig(
        grid_channels=GRID_SHAPE[0], scalar_dim=SCALARS, predict_dynamics=True, device=device, amp_dtype="none", learning_rate=0.001
    )
    bundle = build_cnn_gru_ppo(cfg)
    settings = dict(episodes=episodes, epochs=epochs, batch=batch, seed=seed, device=str(bundle.device))
    history: list[dict[str, Any]] = []
    if resume:
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if saved.get("finetuning") or saved.get("format") != FORMAT or settings != saved["settings"]:
            raise ValueError("resume needs the original training settings")
        bundle.model.load_state_dict(saved["model"])
        bundle.optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for index, stage in enumerate(STAGES):
        if index < len(history):
            continue
        seeds = [(seed + index * episodes + i) % 8000 for i in range(episodes)]
        data = []
        with FastEmbodiedEnv(generator_config=layout(stage)) as env:
            for world_seed in seeds:
                demo, escaped = demonstration(env, world_seed)
                if escaped:
                    data.append(demo)
        if not data:
            raise RuntimeError(f"no successful routes at stage {stage}")
        # Shuffle buckets of similar lengths to limit convolution on padded frames.
        data.sort(key=len)
        rng = np.random.default_rng(seed + index)
        for _ in range(epochs):
            losses = []
            for offset in rng.permutation(np.arange(0, len(data), batch)):
                losses.append(update(bundle, data[offset : offset + batch]))
        history.append(
            dict(
                stage=stage,
                generator=layout(stage),
                seeds=seeds,
                successes=len(data),
                frames=sum(map(len, data)),
                final_loss=float(np.mean(losses)),
            )
        )
        _save(
            checkpoint,
            dict(
                format=FORMAT,
                model=bundle.model.state_dict(),
                optimizer=bundle.optimizer.state_dict(),
                config=asdict(cfg),
                settings=settings,
                history=history,
            ),
        )
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--episodes", type=int, default=192, help="training worlds per stage")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        if "OMP_NUM_THREADS" not in os.environ:
            _torch().set_num_threads(1)
        history = train_navigation(**vars(args))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
