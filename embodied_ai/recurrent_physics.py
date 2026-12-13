"""Train a GRU from public physics observations and planner demonstrations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .imitation import DIM, LEVELS, environment
from .native_rollouts import Batch
from .navigation import NavigationMap
from .train_native import ACTIONS, _masked, _save, _torch

FORMAT = "physics-gru-v1"
WIDTH = DIM + 2 * ACTIONS


def inputs(batch: Batch, previous: int | None) -> np.ndarray:
    row = np.zeros(WIDTH, dtype=np.float32)
    row[:DIM] = batch.features[0]
    row[DIM : DIM + ACTIONS] = batch.masks[0]
    if previous is not None:
        row[DIM + ACTIONS + previous] = 1
    return row


def episode(env: Any, seed: int, learner: Any = None) -> np.ndarray:
    if not 0 <= seed < 8000:
        raise ValueError("demonstrations require training seeds")
    teacher = NavigationMap()
    batch = Batch.unpack(env.reset([0], [(seed, [])]), DIM)
    previous = hidden = None
    rows = []
    while True:
        obs = json.loads(env.public_observation(0))
        teacher.observe(obs)
        slot = teacher.plan(obs)
        if not batch.masks[0, slot]:
            raise RuntimeError("teacher selected an unavailable action")
        x = inputs(batch, previous)
        # Label the learner's state with the teacher, then execute the learner.
        rows.append(np.append(x, np.float32(slot)))
        if learner is not None:
            torch = _torch()
            with torch.inference_mode():
                scores, hidden = forward(learner, torch.from_numpy(x).view(1, 1, WIDTH), hidden)
                slot = int(scores.argmax(-1).item())
        batch = Batch.unpack(env.step(np.array([slot], dtype=np.int64)), DIM)
        previous = slot
        if batch.terminated[0] or batch.truncated[0]:
            return np.stack(rows)


def collect(worlds: int, start: int = 0, learner: Any = None) -> list[np.ndarray]:
    if worlds < 1 or start < 0 or start + worlds > 8000:
        raise ValueError("use training seeds in 0..7999")
    envs = [environment(level) for level in LEVELS]
    return [episode(env, seed, learner) for seed in range(start, start + worlds) for env in envs]


def build() -> Any:
    nn = _torch().nn
    return nn.ModuleDict(
        {
            "encoder": nn.Sequential(nn.Linear(WIDTH, 96), nn.ReLU()),
            "memory": nn.GRU(96, 96, batch_first=True),
            "policy": nn.Linear(96, ACTIONS),
        }
    )


def forward(model: Any, x: Any, hidden: Any = None) -> tuple[Any, Any]:
    out, state = model["memory"](model["encoder"](x), hidden)
    return _masked(model["policy"](out), x[..., DIM : DIM + ACTIONS]), state


def fit(data: list[np.ndarray], epochs: int, batch: int, seed: int, device: str, model: Any = None) -> tuple[Any, list[float]]:
    torch = _torch()
    torch.manual_seed(seed)
    lr = 0.003 if model is None else 0.001
    model = (build() if model is None else model).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    samples = [torch.from_numpy(e) for e in data]
    loss_history = []
    total = sum(map(len, data))
    for _ in range(epochs):
        loss_sum = torch.zeros((), device=device)
        for indices in torch.randperm(len(samples)).split(batch):
            seq = [samples[i] for i in indices.tolist()]
            padded = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True, padding_value=-1).to(device)
            logits, _ = forward(model, padded[..., :WIDTH])
            targets = padded[..., -1].long()
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, ignore_index=-1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.detach() * sum(map(len, seq))
        loss_history.append(loss_sum.item() / total)
    return model.eval(), loss_history


def evaluate(
    model: Any,
    level: str,
    count: int,
    partition: str = "validation",
    *,
    reset_memory: bool = False,
    lanes: int = 1,
    device: str = "cpu",
    trace: bool = False,
) -> dict[str, Any]:
    if partition not in ("validation", "test") or not 1 <= count <= 1000:
        raise ValueError("select 1..1000 validation or test worlds")
    if not 1 <= lanes <= 256 or device not in ("cpu", "auto", "cuda"):
        raise ValueError("select 1..256 lanes and a supported device")
    start = 8000 if partition == "validation" else 9000
    torch = _torch()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable, use auto or cpu")
    lanes = min(lanes, count)
    envs = [environment(level) for _ in range(lanes)]
    model = model.to(device).eval()
    actions: Counter[int] = Counter()
    episodes: list[dict[str, Any]] = [dict(seed=seed, ticks=0, repeats=0, reward=0) for seed in range(start, start + count)]
    active = list(range(lanes))
    pending = lanes
    x = np.zeros((lanes, WIDTH), dtype=np.float32)
    previous = [-1] * lanes

    def reset(i: int) -> None:
        seed = episodes[active[i]]["seed"]
        x[i] = inputs(Batch.unpack(envs[i].reset([0], [(seed, [])]), DIM), None)
        previous[i] = -1

    with torch.inference_mode():
        for i in range(lanes):
            reset(i)
        hidden = None
        while active:
            scores, hidden = forward(model, torch.from_numpy(x[: len(active), None]).to(device), None if reset_memory else hidden)
            slots = scores.argmax(-1).flatten().cpu().numpy()
            finished = []
            for i, episode_id in enumerate(active):
                slot = int(slots[i])
                row = episodes[episode_id]
                batch = Batch.unpack(envs[i].step(slots[i : i + 1]), DIM)
                row["ticks"] += 1
                row["repeats"] += int(previous[i] == slot)
                row["reward"] += int(batch.rewards[0])
                if trace:
                    row.setdefault("trace", []).append(slot)
                actions[slot] += 1
                if batch.terminated[0] or batch.truncated[0]:
                    row["outcome"] = envs[i].terminal_reasons()[0]
                    if pending < count:
                        active[i] = pending
                        pending += 1
                        reset(i)
                        hidden[:, i].zero_()
                    else:
                        finished.append(i)
                else:
                    previous[i] = slot
                    x[i] = inputs(batch, slot)
            # Compact only when draining. Keep each survivor's simulator and GRU state aligned.
            if finished:
                keep = [i for i in range(len(active)) if i not in finished]
                if not keep:
                    break
                active = [active[i] for i in keep]
                envs = [envs[i] for i in keep]
                previous = [previous[i] for i in keep]
                x = x[keep]
                hidden = hidden[:, keep].contiguous()
    wins = sum(e["outcome"] == "escaped" for e in episodes)
    return dict(
        level=level,
        partition=partition,
        reset_memory=reset_memory,
        escapes=wins,
        escape_rate=wins / count,
        actions=dict(actions),
        episodes=episodes,
    )


def train(
    path: Path,
    *,
    worlds: int = 256,
    start: int = 0,
    epochs: int = 16,
    seed: int = 7,
    batch: int = 32,
    device: str = "cpu",
    dagger_worlds: int = 0,
    dagger_epochs: int = 4,
) -> dict[str, Any]:
    if min(worlds, epochs, batch, dagger_epochs) < 1 or min(start, seed, dagger_worlds) < 0 or start + worlds + dagger_worlds > 8000:
        raise ValueError("use positive training sizes and disjoint training seeds in 0..7999")
    if device not in ("cpu", "cuda") or (device == "cuda" and not _torch().cuda.is_available()):
        raise ValueError("choose CPU or an available CUDA device")
    data = collect(worlds, start)
    model, loss = fit(data, epochs, batch, seed, device)
    dagger_loss: list[float] = []
    if dagger_worlds:
        data.extend(collect(dagger_worlds, start + worlds, model.cpu()))
        model, dagger_loss = fit(data, dagger_epochs, batch, seed + 1, device, model)
    info = dict(
        format=FORMAT,
        worlds=worlds,
        start=start,
        epochs=epochs,
        batch=batch,
        device=device,
        transitions=sum(map(len, data)),
        seed=seed,
        loss=loss,
        dagger_worlds=dagger_worlds,
        dagger_epochs=dagger_epochs if dagger_worlds else 0,
        dagger_loss=dagger_loss,
    )
    _save(path, dict(**info, model=model.cpu().state_dict()))
    return info


def load(path: Path) -> Any:
    saved = _torch().load(path, weights_only=True, map_location="cpu")
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        raise ValueError("expected a recurrent physics checkpoint")
    model = build()
    model.load_state_dict(saved["model"])
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("path", type=Path)
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name, default in (
        ("worlds", 256),
        ("start", 0),
        ("epochs", 16),
        ("seed", 7),
        ("batch", 32),
        ("dagger-worlds", 0),
        ("dagger-epochs", 4),
    ):
        training.add_argument("--" + name, type=int, default=default)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("path", type=Path)
    evaluation.add_argument("--level", choices=(*LEVELS, "all"), default="all")
    evaluation.add_argument("--lanes", type=int, default=1)
    evaluation.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    evaluation.add_argument("--count", type=int, default=64)
    evaluation.add_argument("--partition", choices=("validation", "test"), default="validation")
    evaluation.add_argument("--reset-memory", action="store_true", help="discard GRU state every tick for comparison")
    args = vars(parser.parse_args())
    try:
        _torch().set_num_threads(1)
        if args.pop("command") == "train":
            report = train(**args)
        else:
            model = load(args.pop("path"))
            level = args.pop("level")
            levels = LEVELS if level == "all" else (level,)
            results = [evaluate(model, name, **args) for name in levels]
            report = dict(escapes=sum(r["escapes"] for r in results), worlds=len(results) * args["count"], results=results)
        print(json.dumps(report, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
