"""Train a GRU from public physics observations and planner demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from .imitation import DIM, HOLDOUTS, LEVELS, environment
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


def epoch_order(size: int, staged: bool) -> Any:
    """Preserve shuffled order within each layout of the seed-major collection."""
    torch = _torch()
    order = torch.randperm(size)
    if not staged:
        return order
    if size % len(LEVELS):
        raise ValueError("staged training needs complete sets of layouts")
    return order[torch.argsort(order % len(LEVELS), stable=True)]


def fit(
    data: list[np.ndarray], epochs: int, batch: int, seed: int, device: str, model: Any = None, *, curriculum_epochs: int = 0
) -> tuple[Any, list[float]]:
    if not 0 <= curriculum_epochs <= epochs:
        raise ValueError("curriculum epochs must be between zero and total epochs")
    torch = _torch()
    torch.manual_seed(seed)
    lr = 0.003 if model is None else 0.001
    model = (build() if model is None else model).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    samples = [torch.from_numpy(e) for e in data]
    loss_history = []
    total = sum(map(len, data))
    for epoch in range(epochs):
        loss_sum = torch.zeros((), device=device)
        for indices in epoch_order(len(samples), epoch < curriculum_epochs).split(batch):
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
    terminal_sensors: bool = False,
    survival_refill: int | None = None,
    water_actions: bool = False,
    timings: Counter[str] | None = None,
    offset: int = 0,
    public_override: Callable[[int, np.ndarray, int, Callable[[], str]], int] | None = None,
    controller: Callable[[int, np.ndarray, Any, Any, int, int], int] | None = None,
    # Update slots in place before individual overrides.
    batch_controller: Callable[[list[int], np.ndarray, Any, Any, np.ndarray, list[int]], None] | None = None,
) -> dict[str, Any]:
    if partition not in ("validation", "test") or not 1 <= count <= 1000 or offset < 0 or count + offset > 1000:
        raise ValueError("select 1..1000 validation or test worlds")
    if not 1 <= lanes <= 256 or device not in ("cpu", "auto", "cuda"):
        raise ValueError("select 1..256 lanes and a supported device")
    start = (8000 if partition == "validation" else 9000) + offset
    torch = _torch()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable, use auto or cpu")
    lanes = min(lanes, count)
    env = environment(level, lanes=lanes, evaluation_refill=survival_refill or 0, water_actions=water_actions)
    if survival_refill is not None and not hasattr(env, "survival_events"):
        raise RuntimeError("rebuild sim_py with python bootstrap.py --native for survival profiling")
    if lanes > 1 and not hasattr(env, "discard_finished"):
        raise RuntimeError("rebuild sim_py with python bootstrap.py --native for batched evaluation")
    model = model.to(device).eval()
    actions: Counter[int] = Counter()
    episodes: list[dict[str, Any]] = [dict(seed=seed, ticks=0, repeats=0, reward=0) for seed in range(start, start + count)]
    active = list(range(lanes))
    pending = lanes
    x = np.zeros((lanes, WIDTH), dtype=np.float32)
    previous = [-1] * lanes

    def reset(indices: list[int]) -> None:
        states: list[tuple[int, list[int]]] = [(start + active[i], []) for i in indices]
        rows = env.reset(indices, states)
        x[indices, : DIM + ACTIONS] = rows[:, : DIM + ACTIONS]
        x[indices, DIM + ACTIONS :] = 0
        for i in indices:
            previous[i] = -1

    with torch.inference_mode():
        reset(list(range(lanes)))
        hidden = None
        while active:
            if timings is not None:
                then = perf_counter_ns()
            # Keep the new affordance out of the frozen GRU. Only the optional
            # controller sees it. Subsequent inputs still encode the executed action.
            policy_input = x
            if water_actions:
                policy_input = x.copy()
                policy_input[:, DIM + 8] = 0
            scores, hidden = forward(model, torch.from_numpy(policy_input[:, None]).to(device), None if reset_memory else hidden)
            slots = scores.argmax(-1).flatten().cpu().numpy()
            if timings is not None:
                now = perf_counter_ns()
                timings["inference"] += now - then
                then = now
            if batch_controller is not None:
                batch_controller(active, x, hidden, scores, slots, previous)
            if controller is not None:
                for i, episode_id in enumerate(active):
                    slots[i] = controller(episode_id, x[i], hidden[0, i], scores[i], int(slots[i]), previous[i])
            if public_override is not None:
                for i, episode_id in enumerate(active):
                    # Resolve public JSON only for lanes that need symbolic IDs.
                    slots[i] = public_override(episode_id, x[i], int(slots[i]), partial(env.public_observation, i))
            if timings is not None and (controller is not None or batch_controller is not None or public_override is not None):
                now = perf_counter_ns()
                timings["planning"] += now - then
                then = now
            rows = env.step(slots, parallel=len(active) > 64) if lanes > 1 else env.step(slots)
            if timings is not None:
                timings["simulation"] += perf_counter_ns() - then
            x[:, : DIM + ACTIONS] = rows[:, : DIM + ACTIONS]
            x[:, DIM + ACTIONS :] = 0
            if len(active) == 1:
                x[0, DIM + ACTIONS + slots[0]] = 1
                done = [0] if rows[0, -2] or rows[0, -1] else []
            else:
                x[np.arange(len(active)), DIM + ACTIONS + slots] = 1
                done = np.flatnonzero(rows[:, -2:].any(axis=1)).tolist()
            for i, episode_id in enumerate(active):
                slot = int(slots[i])
                row = episodes[episode_id]
                row["ticks"] += 1
                row["repeats"] += int(previous[i] == slot)
                row["reward"] += int(rows[i, -3])
                if trace:
                    row.setdefault("trace", []).append(slot)
                actions[slot] += 1
                previous[i] = slot
            if not done:
                continue
            reasons = env.terminal_reasons()
            for i in done:
                episodes[active[i]]["outcome"] = reasons[i]
                if survival_refill is not None:
                    events = env.survival_events(i)
                    if water_actions:
                        episodes[active[i]]["drinks"] = [tick for kind, tick in events if kind == "ItemConsumed"]
                    episodes[active[i]].update(
                        pickups=[tick for kind, tick in events if kind == "ItemPickedUp"],
                        opens=[tick for kind, tick in events if kind == "DoorOpened"],
                        dehydration_ticks=sum(kind == "DehydrationDamage" for kind, _ in events),
                        truncated=bool(rows[i, -1]),
                    )
                if terminal_sensors:
                    episodes[active[i]]["resources"] = {
                        key: round(float(value) * 100) for key, value in zip(("health", "energy", "hydration"), rows[i, :3], strict=True)
                    }
            refill = done[: count - pending]
            if refill:
                for i in refill:
                    active[i] = pending
                    pending += 1
                reset(refill)
                hidden[:, refill] = 0
            # Drop completed lanes only after new seeds have taken their places.
            if len(done) > len(refill):
                finished = set(done[len(refill) :])
                keep = [i for i in range(len(active)) if i not in finished]
                if not keep:
                    break
                env.discard_finished()
                active = [active[i] for i in keep]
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
    curriculum_epochs: int = 0,
) -> dict[str, Any]:
    if not 0 <= curriculum_epochs <= epochs:
        raise ValueError("curriculum epochs must be between zero and total epochs")
    if min(worlds, epochs, batch, dagger_epochs) < 1 or min(start, seed, dagger_worlds) < 0 or start + worlds + dagger_worlds > 8000:
        raise ValueError("use positive training sizes and disjoint training seeds in 0..7999")
    if device not in ("cpu", "cuda") or (device == "cuda" and not _torch().cuda.is_available()):
        raise ValueError("choose CPU or an available CUDA device")
    data = collect(worlds, start)
    model, loss = fit(data, epochs, batch, seed, device, curriculum_epochs=curriculum_epochs)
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
        curriculum_epochs=curriculum_epochs,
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


def paired_summary(pairs: list[dict[str, Any]], baseline_key: str, candidate_key: str) -> dict[str, Any]:
    if not pairs:
        raise ValueError("no paired episodes")
    # Resample seed numbers as blocks since layouts reuse the same seeds.
    deltas: Counter[int] = Counter()
    counts: Counter[int] = Counter()
    wins = losses = baseline = 0
    for pair in pairs:
        a, b = pair[baseline_key], pair[candidate_key]
        if a["seed"] != b["seed"]:
            raise ValueError("unpaired seeds")
        initial = int(a["outcome"] == "escaped")
        delta = int(b["outcome"] == "escaped") - initial
        wins += int(delta > 0)
        losses += int(delta < 0)
        baseline += initial
        deltas[a["seed"]] += delta
        counts[a["seed"]] += 1
    effects = np.array([deltas[s] / counts[s] for s in sorted(counts)])
    rng = np.random.default_rng(0)
    intervals = rng.choice(effects, size=(2000, len(effects))).mean(axis=1)
    return dict(
        episodes=len(pairs),
        baseline_escapes=baseline,
        candidate_escapes=baseline + wins - losses,
        gained=wins,
        lost=losses,
        delta=(wins - losses) / len(pairs),
        delta_ci95=np.quantile(intervals, [0.025, 0.975]).tolist(),
    )


def compare(baseline: Path, candidate: Path, *, count: int = 64, offset: int = 0, lanes: int = 32, holdout: bool = False) -> dict[str, Any]:
    """Run both checkpoints on the same validation seeds and layout families."""
    models = [load(path) for path in (baseline, candidate)]
    hashes = []
    for path in (baseline, candidate):
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    pairs = []
    levels = {}
    for level in HOLDOUTS if holdout else LEVELS:
        a, b = [evaluate(model, level, count, lanes=lanes, offset=offset, terminal_sensors=True)["episodes"] for model in models]
        subset = [dict(level=level, baseline=x, candidate=y) for x, y in zip(a, b, strict=True)]
        levels[level] = paired_summary(subset, "baseline", "candidate")
        pairs.extend(subset)
    return dict(
        baseline_sha256=hashes[0],
        candidate_sha256=hashes[1],
        count=count,
        offset=offset,
        lanes=lanes,
        levels=levels,
        summary=paired_summary(pairs, "baseline", "candidate"),
        pairs=pairs,
    )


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
        ("curriculum-epochs", 0),
        ("dagger-worlds", 0),
        ("dagger-epochs", 4),
    ):
        training.add_argument("--" + name, type=int, default=default)
    comparison = commands.add_parser("compare")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--count", type=int, default=64)
    comparison.add_argument("--offset", type=int, default=0)
    comparison.add_argument("--lanes", type=int, default=32)
    comparison.add_argument("--holdout", action="store_true")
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
        command = args.pop("command")
        if command == "train":
            report = train(**args)
        elif command == "compare":
            report = compare(**args)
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
