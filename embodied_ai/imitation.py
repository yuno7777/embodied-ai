"""Behavioral cloning from public, training-only physics trajectories."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .native_rollouts import Batch, _new_env, feature_dim
from .navigation import NavigationMap, Point, neighbors
from .train_native import ACTIONS, TrainConfig, _masked, _save, _torch, policy_network

LEVELS = ("default", "service", "vault", "cycling")
HOLDOUTS = ("wide", "five-room")
FORMAT = "physics-clone-v1"
DIM = feature_dim(True)


def environment(level: str, key_actions: bool = True, *, lanes: int = 1, evaluation_refill: int = 0, water_actions: bool = False) -> Any:
    from .train_navigation import challenge

    if not 0 <= evaluation_refill <= 99 or (evaluation_refill and not key_actions):
        raise ValueError("use 0..99 refill units with key-action physics")
    if water_actions and (evaluation_refill or not key_actions):
        raise ValueError("water actions require key-action physics without a refill")
    if level == "default" and not key_actions:
        return _new_env(lanes, "normal", True)
    try:
        from sim_py import PyEncodedVecEnv
    except ImportError as exc:
        raise RuntimeError("install sim_py with python bootstrap.py --native") from exc

    cfg: dict[str, Any] | None
    if level in HOLDOUTS:
        rooms = 5 if level == "five-room" else 4
        cfg = dict(
            challenge("cycling") or {},
            min_width=19,
            max_width=23,
            min_height=11,
            max_height=13,
            min_rooms=rooms,
            max_rooms=rooms,
            max_attempts=64,
        )
    elif level in LEVELS:
        cfg = challenge(level)
    else:
        raise ValueError("unknown level")
    try:
        options: dict[str, Any] = {"evaluation_refill": evaluation_refill} if evaluation_refill else {}
        if water_actions:
            options["water_actions"] = True
        return PyEncodedVecEnv(
            lanes, generator_config_json=json.dumps(cfg) if cfg else None, physics=True, key_actions=key_actions, **options
        )
    except TypeError as exc:
        raise RuntimeError("rebuild the extension with python bootstrap.py --native") from exc


class Trail:
    """Episode-local observations and visit counts, with no route search."""

    def __init__(self) -> None:
        self.memory = NavigationMap()
        self.visits: Counter[Point] = Counter()
        self.previous: Point | None = None
        self.stage = (False, False)

    def inputs(self, obs: dict[str, Any]) -> np.ndarray:
        m = self.memory
        before = m.pose
        m.observe(obs)
        if m.pose != before:
            self.previous = before
        stage = (m.carrying, m.exit_open)
        if stage != self.stage:
            self.visits.clear()
            self.previous = None
            self.stage = stage
        self.visits[m.pose] += 1
        x, y = m.pose
        adjacent = neighbors(m.pose)
        # Geometric bearing only. No path distance, teacher action or hidden map.
        unknown = [p for p in m.floor if any(q not in m.seen for q in neighbors(p))]
        goal = m.goal or min(unknown, key=lambda p: (abs(p[0] - x) + abs(p[1] - y), p), default=m.pose)
        rows = []
        for i, p in enumerate(adjacent):
            dx, dy = p[0] - x, p[1] - y
            projection = (goal[0] - x) * dx + (goal[1] - y) * dy
            onward = [q for q in neighbors(p) if q != m.pose]
            rows.append(
                [
                    p == goal,
                    projection > 0,
                    projection < 0,
                    m.goal is not None,
                    self.visits[p] == 0,
                    min(self.visits[p], 12) / 12,
                    p == self.previous,
                    p in m.hazards,
                    p in m.floor,
                    p in unknown,
                    sum(q in m.floor for q in onward) / 3,
                    sum(q in m.floor and not self.visits[q] for q in onward) / 3,
                    sum(q not in m.seen for q in onward) / 3,
                    obs["motion"]["velocity"][0] * dx / 1024 + obs["motion"]["velocity"][1] * dy / 1024,
                    i / 4,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def demonstration(env: Any, seed: int) -> tuple[np.ndarray, bool]:
    if not 0 <= seed < 8000:
        raise ValueError("use training seeds 0 through 7999")
    batch = Batch.unpack(env.reset([0], [(seed, [])]), DIM)
    trail = Trail()
    rows = []
    while True:
        obs = json.loads(env.public_observation(0))
        inputs = trail.inputs(obs)
        slot = trail.memory.plan(obs)
        if not batch.masks[0, slot]:
            raise RuntimeError("teacher action is masked")
        rows.append(np.concatenate((batch.features[0], batch.masks[0], inputs.ravel(), [slot]), dtype=np.float32))
        batch = Batch.unpack(env.step(np.array([slot], dtype=np.int64)), DIM)
        if batch.terminated[0] or batch.truncated[0]:
            return np.stack(rows), env.terminal_reasons()[0] == "escaped"


def collect(start: int, worlds: int) -> np.ndarray:
    if start < 0 or worlds < 1 or start + worlds > 8000:
        raise ValueError("demonstrations must stay within training seeds 0 through 7999")
    env = _new_env(1, "normal", True)
    return np.concatenate([demonstration(env, seed)[0] for seed in range(start, start + worlds)])


def build(kind: str) -> Any:
    if kind in ("dqn", "ppo"):
        return policy_network(TrainConfig(algorithm=kind, physics=True))
    if kind != "trail":
        raise ValueError("choose trail, dqn or ppo")
    nn = _torch().nn
    return nn.ModuleDict(
        {
            "move": nn.Sequential(nn.Linear(15, 48), nn.ReLU(), nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1)),
            "interact": nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, ACTIONS - 4)),
        }
    )


def logits(model: Any, kind: str, features: Any, memory: Any) -> Any:
    if kind != "trail":
        return model(features)[:, :ACTIONS]
    moves = model["move"](memory.reshape(-1, 4, 15)).squeeze(-1)
    other = model["interact"](features[:, 4:5])
    return _torch().cat((moves, other), dim=1)


def fit(kind: str, data: np.ndarray, epochs: int, seed: int, batch: int, device: str) -> tuple[Any, list[float]]:
    torch = _torch()
    torch.manual_seed(seed)
    model = build(kind).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    rows = torch.from_numpy(data)
    history = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(data)).split(batch):
            part = rows.index_select(0, idx).to(device)
            pred = logits(model, kind, part[:, :DIM], part[:, DIM + ACTIONS : -1])
            loss = torch.nn.functional.cross_entropy(_masked(pred, part[:, DIM : DIM + ACTIONS]), part[:, -1].long())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(idx)
        history.append(total.item() / len(data))
    return model.eval(), history


def evaluate_clone(
    model: Any, kind: str, count: int, partition: str = "validation", *, level: str = "default", key_actions: bool = False
) -> dict[str, Any]:
    if partition not in ("validation", "test") or not 1 <= count <= 1000:
        raise ValueError("use 1 to 1000 validation or test worlds")
    start = 8000 if partition == "validation" else 9000
    env = environment(level, key_actions)
    torch = _torch()
    model = model.cpu().eval()
    episodes = []
    actions: Counter[int] = Counter()
    with torch.inference_mode():
        for seed in range(start, start + count):
            batch = Batch.unpack(env.reset([0], [(seed, [])]), DIM)
            trail = Trail() if kind == "trail" else None
            ticks = reward = 0
            while True:
                memory = None
                if trail is not None:
                    memory = torch.from_numpy(trail.inputs(json.loads(env.public_observation(0))))
                scores = logits(model, kind, torch.from_numpy(batch.features), memory)
                slot = _masked(scores, torch.from_numpy(batch.masks)).argmax(1).item()
                batch = Batch.unpack(env.step(np.array([slot], dtype=np.int64)), DIM)
                actions[slot] += 1
                ticks += 1
                reward += int(batch.rewards[0])
                if batch.terminated[0] or batch.truncated[0]:
                    episodes.append(dict(seed=seed, ticks=ticks, reward=reward, outcome=env.terminal_reasons()[0]))
                    break
    wins = sum(e["outcome"] == "escaped" for e in episodes)
    return dict(
        level=level,
        key_actions=key_actions,
        partition=partition,
        escapes=wins,
        escape_rate=wins / count,
        actions=dict(actions),
        episodes=episodes,
    )


def load_clone(path: Path) -> tuple[Any, dict[str, Any]]:
    saved = _torch().load(path, weights_only=True, map_location="cpu")
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        raise ValueError("expected a physics imitation checkpoint")
    model = build(saved["kind"])
    model.load_state_dict(saved["model"])
    return model.eval(), saved


def train_clone(
    path: Path,
    kind: str = "trail",
    *,
    worlds: int = 512,
    start: int = 0,
    epochs: int = 12,
    seed: int = 7,
    batch: int = 512,
    device: str = "cpu",
) -> dict[str, Any]:
    if kind not in ("ppo", "dqn", "trail") or min(epochs, batch) < 1 or seed < 0:
        raise ValueError("choose a valid policy, positive epochs and batch size, and a nonnegative seed")
    if device not in ("cpu", "cuda") or (device == "cuda" and not _torch().cuda.is_available()):
        raise ValueError("choose CPU or an available CUDA device")
    data = collect(start, worlds)
    model, loss = fit(kind, data, epochs, seed, batch, device)
    info = dict(
        format=FORMAT,
        kind=kind,
        worlds=worlds,
        start=start,
        epochs=epochs,
        batch=batch,
        seed=seed,
        device=device,
        transitions=len(data),
        loss=loss,
    )
    _save(path, dict(**info, model=model.cpu().state_dict()))
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="clone a planner on training worlds")
    training.add_argument("path", type=Path)
    training.add_argument("--kind", choices=("trail", "dqn", "ppo"), default="trail")
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name, default in (("start", 0), ("worlds", 512), ("epochs", 12), ("batch", 512), ("seed", 7)):
        training.add_argument("--" + name, type=int, default=default)
    evaluation = commands.add_parser("evaluate", help="run greedy inference without the teacher")
    evaluation.add_argument("path", type=Path)
    evaluation.add_argument("--level", choices=LEVELS, default="default")
    evaluation.add_argument("--key-actions", action="store_true", help="use matching keys and doors only")
    evaluation.add_argument("--count", type=int, default=64)
    evaluation.add_argument("--partition", choices=("validation", "test"), default="validation")
    args = vars(parser.parse_args())
    try:
        _torch().set_num_threads(1)
        if args.pop("command") == "train":
            result = train_clone(**args)
        else:
            model, saved = load_clone(args.pop("path"))
            result = dict(kind=saved["kind"], **evaluate_clone(model, saved["kind"], **args))
        print(json.dumps(result, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
