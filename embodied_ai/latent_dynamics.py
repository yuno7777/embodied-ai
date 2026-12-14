"""Action-conditioned dynamics and optional lookahead for a frozen physics GRU."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from . import recurrent_physics as rp
from .imitation import DIM, LEVELS, environment
from .native_rollouts import MOTION_FEATURES, Batch
from .train_native import ACTIONS, _masked, _save, _torch

FORMAT = "latent-physics-v1"
HIDDEN = 96
MOTION = len(MOTION_FEATURES)
STATE = HIDDEN + 3 + MOTION + ACTIONS
CROSS = HIDDEN + 3 + MOTION_FEATURES.index("north")
MOVES = np.array([[0, -1], [0, 1], [1, 0], [-1, 0], [0, 0]])


def advance(actor: Any, batch: Batch, previous: int | None, hidden: Any) -> tuple[Any, Any, np.ndarray]:
    torch = _torch()
    x = torch.from_numpy(rp.inputs(batch, previous)).view(1, 1, rp.WIDTH)
    scores, hidden = rp.forward(actor, x, hidden)
    state = np.concatenate((hidden[0, 0].numpy(), batch.features[0, :3], batch.features[0, -MOTION:], batch.masks[0]))
    return scores, hidden, state


def trajectory(actor: Any, env: Any, seed: int, epsilon: float) -> np.ndarray:
    """Keep the real terminal successor. No reset is part of a trajectory."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    batch = Batch.unpack(env.reset([0], [(seed, [])]), DIM)
    rows = []
    with torch.inference_mode():
        scores, hidden, state = advance(actor, batch, None, None)
        while True:
            slot = int(scores.argmax().item())
            if rng.random() < epsilon:
                slot = int(rng.choice(np.flatnonzero(batch.masks[0])))
            batch = Batch.unpack(env.step(np.array([slot], dtype=np.int64)), DIM)
            scores, hidden, successor = advance(actor, batch, slot, hidden)
            done = bool(batch.terminated[0] or batch.truncated[0])
            rows.append(np.concatenate((state, [slot, batch.rewards[0], done], successor), dtype=np.float32))
            if done:
                return np.stack(rows)
            state = successor


def collect(actor: Any, start: int, count: int, *, validation: bool = False, greedy: bool = False) -> list[np.ndarray]:
    lo, hi = (8000, 9000) if validation else (0, 8000)
    if count < 1 or start < lo or start + count > hi:
        raise ValueError(f"select a positive number of seeds inside [{lo}, {hi})")
    envs = [environment(level) for level in LEVELS]
    actor.cpu().eval()
    return [
        trajectory(actor, env, seed, 0.0 if greedy else (0.0, 0.1, 0.3, 0.6)[(seed + i) % 4])
        for seed in range(start, start + count)
        for i, env in enumerate(envs)
    ]


def build() -> Any:
    nn = _torch().nn
    # Extra outputs represent no crossing, clipped reward and termination.
    return nn.Sequential(nn.Linear(STATE + ACTIONS, 192), nn.SiLU(), nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, STATE + 23))


def raw(model: Any, state: Any, actions: Any) -> Any:
    torch = _torch()
    controls = torch.nn.functional.one_hot(actions.long(), ACTIONS).float()
    return model(torch.cat((state, controls), dim=1))


def crossing_logits(output: Any) -> Any:
    return _torch().cat((output[:, CROSS : CROSS + 4], output[:, STATE : STATE + 1]), dim=1)


def crossing(state: Any) -> Any:
    torch = _torch()
    bits = state[:, CROSS : CROSS + 4]
    return torch.cat((bits, 1 - bits.sum(1, keepdim=True)), dim=1).argmax(1)


def objective(output: Any, rows: Any) -> Any:
    f = _torch().nn.functional
    target = rows[:, -STATE:]
    return (
        f.mse_loss(output[:, :HIDDEN], target[:, :HIDDEN])
        + f.mse_loss(output[:, HIDDEN:CROSS], target[:, HIDDEN:CROSS])
        + f.mse_loss(output[:, CROSS + 4 : STATE - ACTIONS], target[:, CROSS + 4 : STATE - ACTIONS])
        + f.cross_entropy(crossing_logits(output), crossing(target))
        + f.binary_cross_entropy_with_logits(output[:, STATE - ACTIONS : STATE], target[:, -ACTIONS:])
        + f.cross_entropy(output[:, STATE + 1 : -1], rows[:, STATE + 1].clamp(-10, 10).long() + 10)
        + f.binary_cross_entropy_with_logits(output[:, -1], rows[:, STATE + 2])
    )


def predict(model: Any, state: Any, actions: Any) -> tuple[Any, Any, Any]:
    return decode(raw(model, state, actions))


def decode(output: Any) -> tuple[Any, Any, Any]:
    torch = _torch()
    nxt = output[:, :STATE].clone()
    nxt[:, :HIDDEN].clamp_(-1, 1)
    direction = crossing_logits(output).argmax(1)
    nxt[:, CROSS : CROSS + 4] = torch.nn.functional.one_hot(direction, 5)[:, :4]
    nxt[:, -ACTIONS:] = (nxt[:, -ACTIONS:] > 0).float()
    # Wait is always legal for live lanes. Future masks are estimates only.
    nxt[:, -ACTIONS + 5] = 1
    return nxt, (output[:, STATE + 1 : -1].argmax(1) - 10).float(), output[:, -1].sigmoid()


def training_state(output: Any) -> Any:
    """Use hard rollout decisions in the forward pass and soft gradients in training."""
    torch = _torch()
    prob = crossing_logits(output).softmax(1)
    hard = torch.nn.functional.one_hot(prob.argmax(1), 5)
    direction = hard + (prob - prob.detach())
    mask = output[:, STATE - ACTIONS : STATE].sigmoid()
    flags = (mask > 0.5).float() + (mask - mask.detach())
    flags[:, 5] = 1
    return torch.cat(
        (
            output[:, :HIDDEN].clamp(-1, 1),
            output[:, HIDDEN:CROSS],
            direction[:, :4],
            output[:, CROSS + 4 : STATE - ACTIONS],
            flags,
        ),
        dim=1,
    )


def sequence_loss(model: Any, rows: Any, indices: Any, horizon: int) -> Any:
    """Train on predicted states and real controls, including each terminal target."""
    sample = rows.index_select(0, indices)
    state = sample[:, :STATE]
    total = rows.new_zeros(())
    count = 0
    for depth in range(horizon):
        output = raw(model, state, sample[:, STATE])
        total = total + objective(output, sample) * len(indices)
        count += len(indices)
        if depth + 1 == horizon:
            break
        live = sample[:, STATE + 2] == 0
        indices = indices[live] + 1
        if not len(indices):
            break
        state = training_state(output[live])
        sample = rows.index_select(0, indices)
    return total / count


def validate_trajectories(episodes: list[np.ndarray]) -> None:
    if not episodes or any(
        e.ndim != 2 or e.shape[1] != 2 * STATE + 3 or not len(e) or e[-1, STATE + 2] != 1 or e[:-1, STATE + 2].any() for e in episodes
    ):
        raise ValueError("each trajectory must end with exactly one terminal row")


def fit(data: list[np.ndarray], epochs: int, batch: int, seed: int, device: str, horizon: int = 1) -> tuple[Any, list[float]]:
    torch = _torch()
    if not 1 <= horizon <= 8:
        raise ValueError("use a horizon from 1 to 8")
    validate_trajectories(data)
    torch.manual_seed(seed)
    model = build().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    rows = torch.from_numpy(np.concatenate(data))
    if horizon > 1:
        rows = rows.to(device)
    history = []
    for epoch in range(epochs):
        depth = min(epoch + 1, horizon)
        total = torch.zeros((), device=device)
        for idx in torch.randperm(len(rows)).split(batch):
            if depth == 1:
                sample = rows.index_select(0, idx.to(rows.device)).to(device)
                loss = objective(raw(model, sample[:, :STATE], sample[:, STATE]), sample)
            else:
                loss = sequence_loss(model, rows, idx.to(device), depth)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(idx)
        history.append(total.item() / len(rows))
    return model.cpu().eval(), history


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calibration_error(probability: Any, observed: Any) -> float:
    """Sample-weighted absolute reliability gap in ten equal-width bins."""
    torch = _torch()
    probability = probability.flatten().double()
    observed = observed.flatten().double()
    if probability.shape != observed.shape or not probability.numel():
        raise ValueError("calibration requires matching, nonempty samples")
    if not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("invalid forecast probability")
    bins = (probability * 10).long().clamp_max(9)
    gaps = torch.bincount(bins, weights=probability - observed, minlength=10)
    return float(gaps.abs().sum().item() / probability.numel())


def reliability(output: Any, truth: Any, target: Any, live: Any) -> dict[str, Any]:
    """Compare crossing confidence with correctness and mask probabilities with legality."""
    probabilities = crossing_logits(output).softmax(1)
    confidence, prediction = probabilities.max(1)
    correct = (prediction == truth).float()
    trusted = confidence >= 0.8
    # The planner forces wait legal. Terminal states have no next decision.
    columns = [i for i in range(ACTIONS) if i != 5]
    masks = output[live, STATE - ACTIONS : STATE][:, columns].sigmoid()
    actual = target[live, -ACTIONS:][:, columns]
    return dict(
        crossing_confidence=confidence.mean().item(),
        crossing_ece=calibration_error(confidence, correct),
        confident_samples=int(trusted.sum().item()),
        confident_accuracy=correct[trusted].mean().item() if trusted.any() else None,
        mask_samples=masks.numel(),
        mask_brier=(masks - actual).square().mean().item() if masks.numel() else None,
        mask_ece=calibration_error(masks, actual) if masks.numel() else None,
    )


def stalled_starts(episodes: list[np.ndarray], patience: int) -> np.ndarray:
    """Reconstruct search eligibility from public motion before the recorded action."""
    if patience < 1:
        raise ValueError("stall patience must be positive")
    flags = []
    for episode in episodes:
        memory = SearchMemory()
        for row in episode:
            slot = int(row[STATE])
            flags.append(memory.eligible(slot, patience))
            # The successor ends with motion followed by the next action mask.
            memory.observe(row[-MOTION - ACTIONS : -ACTIONS], slot)
    return np.array(flags, dtype=bool)


def forecast(model: Any, episodes: list[np.ndarray], horizon: int, *, stall_patience: int | None = None) -> list[dict[str, Any]]:
    """Replay recorded controls open-loop. Never cross an episode boundary."""
    if not 1 <= horizon <= 8:
        raise ValueError("use a horizon from 1 to 8")
    torch = _torch()
    validate_trajectories(episodes)
    if not any(len(e) >= horizon for e in episodes):
        raise ValueError("no trajectory covers this horizon")
    flags = torch.from_numpy(stalled_starts(episodes, stall_patience)) if stall_patience is not None else None
    # Keep all available starts. Remove each terminal row before continuing.
    rows = torch.from_numpy(np.concatenate(episodes))
    starts = rows[:, :STATE]
    state = starts
    indices = torch.arange(len(rows))
    reports = []
    with torch.inference_mode():
        for k in range(horizon):
            if k:
                live = rows[indices, STATE + 2] == 0
                indices = indices[live] + 1
                starts = starts[live]
                state = state[live]
            future = rows[indices]
            output = raw(model, state, future[:, STATE])
            state, reward, done = decode(output)
            target = future[:, -STATE:]
            truth = crossing(target)
            y = future[:, STATE + 2]
            r = future[:, STATE + 1].clamp(-10, 10)
            reports.append(
                dict(
                    depth=k + 1,
                    samples=len(future),
                    crossing_accuracy=(crossing(state) == truth).float().mean().item(),
                    persistence_accuracy=(crossing(starts) == truth).float().mean().item(),
                    stationary_accuracy=(truth == 4).float().mean().item(),
                    hidden_mse=(state[:, :HIDDEN] - target[:, :HIDDEN]).square().mean().item(),
                    persistence_hidden_mse=(starts[:, :HIDDEN] - target[:, :HIDDEN]).square().mean().item(),
                    mask_exact=(state[:, -ACTIONS:] == target[:, -ACTIONS:]).all(1).float().mean().item(),
                    reward_mae=(reward - r).abs().mean().item(),
                    step_cost_mae=(-1 - r).abs().mean().item(),
                    terminal_brier=(done - y).square().mean().item(),
                    terminal_count=int(y.sum().item()),
                    reliability=reliability(output, truth, target, y == 0),
                )
            )
            if flags is not None:
                # Preserve the classification of the start, not the later target.
                stalled = flags[indices - k]
                for name, mask in (("stalled", stalled), ("other", ~stalled)):
                    size = int(mask.sum().item())
                    group: dict[str, Any] = dict(samples=size)
                    if size:
                        group.update(
                            crossing_accuracy=(crossing(state[mask]) == truth[mask]).float().mean().item(),
                            reliability=reliability(output[mask], truth[mask], target[mask], y[mask] == 0),
                        )
                    reports[-1][name] = group
    return reports


def choose(
    actor: Any,
    model: Any,
    current: np.ndarray,
    scores: Any,
    visits: Counter[tuple[int, int]],
    position: tuple[int, int],
    horizon: int,
    min_confidence: float = 0.0,
    depths: Counter[int] | None = None,
) -> int:
    """Score legal first moves, following the frozen policy in predicted states."""
    torch = _torch()
    candidates = np.flatnonzero(current[-ACTIONS:][:4])
    if not len(candidates):
        if depths is not None:
            depths[0] += 1
        return int(scores.argmax().item())
    slots = torch.from_numpy(candidates.astype(np.int64))
    state = torch.from_numpy(current).expand(len(slots), -1)
    locations = np.tile(position, (len(slots), 1))
    weight = np.ones(len(slots))
    values = scores.flatten()[slots].numpy() * 0.07
    used = 0
    for step in range(horizon):
        output = raw(model, state, slots)
        # Compare all actions over the same reliable prefix.
        if min_confidence and crossing_logits(output).softmax(1).amax(1).min().item() < min_confidence:
            break
        used += 1
        state, reward, done = decode(output)
        direction = crossing(state).numpy()
        locations += MOVES[direction]
        for i, (x, y) in enumerate(locations):
            novelty = 1 / (1 + visits[(int(x), int(y))]) if direction[i] != 4 else 0
            values[i] += weight[i] * (novelty + 0.1 * float(reward[i]))
        if step + 1 == horizon:
            break
        weight *= 0.9 * (1 - done.numpy())
        slots = _masked(actor["policy"](state[:, :HIDDEN]), state[:, -ACTIONS:]).argmax(1)
    if depths is not None:
        depths[used] += 1
    return int(candidates[values.argmax()]) if used else int(scores.argmax().item())


@dataclass
class SearchMemory:
    position: tuple[int, int] = (0, 0)
    visits: Counter[tuple[int, int]] = field(default_factory=lambda: Counter({(0, 0): 1}))
    depths: Counter[int] = field(default_factory=Counter)
    stalled: int = 0
    changes: int = 0

    def eligible(self, slot: int, patience: int) -> bool:
        return self.stalled >= patience and slot not in (6, 7)

    def observe(self, features: np.ndarray, previous: int) -> None:
        dx, dy = features[-MOTION + 8 : -MOTION + 12] @ MOVES[:4]
        self.position = self.position[0] + int(dx), self.position[1] + int(dy)
        self.stalled = 0 if self.position not in self.visits or previous in (6, 7) else self.stalled + 1
        self.visits[self.position] += 1


def rollout(
    actor: Any,
    model: Any,
    env: Any,
    seed: int,
    horizon: int,
    patience: int,
    min_confidence: float = 0.0,
    *,
    timings: Counter[str] | None = None,
    trace: bool = False,
) -> dict[str, Any]:
    """Use odometry from public crossings. Replan only after exploration stalls."""
    torch = _torch()
    batch = Batch.unpack(env.reset([0], [(seed, [])]), DIM)
    previous = hidden = None
    memory = SearchMemory()
    actions = []
    ticks = reward = 0
    with torch.inference_mode():
        while True:
            if timings is not None:
                then = perf_counter_ns()
            scores, hidden, state = advance(actor, batch, previous, hidden)
            slot = int(scores.argmax().item())
            if timings is not None:
                timings["inference"] += perf_counter_ns() - then
            if model is not None and memory.eligible(slot, patience):
                if timings is not None:
                    then = perf_counter_ns()
                selected = choose(actor, model, state, scores, memory.visits, memory.position, horizon, min_confidence, memory.depths)
                if timings is not None:
                    timings["planning"] += perf_counter_ns() - then
                memory.changes += int(selected != slot)
                slot = selected
            if timings is not None:
                then = perf_counter_ns()
            batch = Batch.unpack(env.step(np.array([slot], dtype=np.int64)), DIM)
            if timings is not None:
                timings["simulation"] += perf_counter_ns() - then
            if model is not None:
                memory.observe(batch.features[0], slot)
            if trace:
                actions.append(slot)
            ticks += 1
            previous = slot
            reward += int(batch.rewards[0])
            if batch.terminated[0] or batch.truncated[0]:
                return dict(
                    seed=seed,
                    ticks=ticks,
                    reward=reward,
                    searches=sum(memory.depths.values()),
                    changes=memory.changes,
                    depths=dict(memory.depths),
                    **({"trace": actions} if trace else {}),
                    outcome=env.terminal_reasons()[0],
                )


def train(
    actor_path: Path,
    path: Path,
    *,
    start: int = 512,
    count: int = 128,
    epochs: int = 16,
    batch: int = 512,
    seed: int = 7,
    device: str = "cpu",
    horizon: int = 1,
) -> dict[str, Any]:
    if not 1 <= horizon <= 8:
        raise ValueError("use a horizon from 1 to 8")
    if min(epochs, batch) < 1 or seed < 0:
        raise ValueError("use positive epochs and batch size and a nonnegative seed")
    if path.resolve() == actor_path.resolve():
        raise ValueError("save dynamics separately from the frozen policy")
    if device not in ("cpu", "cuda") or (device == "cuda" and not _torch().cuda.is_available()):
        raise ValueError("choose CPU or an available CUDA device")
    actor = rp.load(actor_path)
    checksum = digest(actor_path)
    data = collect(actor, start, count)
    model, history = fit(data, epochs, batch, seed, device, horizon)
    info = dict(
        format=FORMAT,
        actor_sha256=checksum,
        start=start,
        count=count,
        epochs=epochs,
        horizon=horizon,
        batch=batch,
        seed=seed,
        device=device,
        transitions=sum(map(len, data)),
        loss=history,
    )
    _save(path, dict(**info, model=model.state_dict()))
    return info


def load(actor_path: Path, path: Path) -> tuple[Any, Any]:
    saved = _torch().load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        raise ValueError("expected a latent physics checkpoint")
    if saved["actor_sha256"] != digest(actor_path):
        raise ValueError("use the original GRU checkpoint paired with these dynamics")
    model = build()
    model.load_state_dict(saved["model"])
    return rp.load(actor_path), model.eval()


def summarize(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = rp.paired_summary(pairs, "greedy", "lookahead")
    metrics["greedy_escapes"] = metrics.pop("baseline_escapes")
    metrics["lookahead_escapes"] = metrics.pop("candidate_escapes")
    metrics["searches"] = sum(p["lookahead"]["searches"] for p in pairs)
    metrics["changed_actions"] = sum(p["lookahead"]["changes"] for p in pairs)
    return metrics


def search_device(device: str, grouped: bool) -> str:
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("select auto, cpu or cuda")
    if device == "auto":
        return "cuda" if grouped and _torch().cuda.is_available() else "cpu"
    if device == "cuda":
        if not grouped:
            raise ValueError("CUDA planning requires --group-search")
        if not _torch().cuda.is_available():
            raise ValueError("CUDA unavailable, use auto or cpu")
    return device


def imagined_steps(actor: Any, model: Any, state: Any, actions: Any, horizon: int, adaptive: bool) -> Iterator[tuple[Any, Any, Any, Any]]:
    """Keep successor states and predicted controls on the model device."""
    for step in range(horizon):
        output = raw(model, state, actions)
        state, reward, done = decode(output)
        confidence = crossing_logits(output).softmax(1).amax(1) if adaptive else None
        yield crossing(state), reward, done, confidence
        if step + 1 < horizon:
            actions = _masked(actor["policy"](state[:, :HIDDEN]), state[:, -ACTIONS:]).argmax(1)


def host_steps(steps: Iterator[tuple[Any, Any, Any, Any]], packed: bool) -> Iterator[tuple[Any, Any, Any, Any]]:
    """Transfer GPU predictions in one block. CPU evaluation can stop early."""
    if not packed:
        for direction, reward, done, confidence in steps:
            yield direction.numpy(), reward.numpy(), done.numpy(), confidence.numpy() if confidence is not None else None
        return
    torch = _torch()
    rows = [torch.stack([v.float() for v in step if v is not None], dim=1) for step in steps]
    for row in torch.stack(rows).cpu().numpy():
        yield row[:, 0].astype(np.int64), row[:, 1], row[:, 2], row[:, 3] if row.shape[1] == 4 else None


def grouped_search(
    actor: Any,
    model: Any,
    x: np.ndarray,
    hidden: Any,
    scores: Any,
    slots: np.ndarray,
    active: list[int],
    memories: list[SearchMemory],
    ready: list[int],
    horizon: int,
    min_confidence: float,
) -> None:
    """Batch legal first moves and apply confidence cutoffs independently per episode."""
    torch = _torch()
    # owners indexes ready, lanes indexes active, and active indexes episode memory.
    owners, candidates = np.nonzero(x[ready, DIM : DIM + 4])
    sizes = np.bincount(owners, minlength=len(ready))
    live = sizes > 0
    used = np.zeros(len(ready), dtype=int)
    if len(candidates):
        lanes = np.asarray(ready)[owners]
        features = x[lanes]
        actions = torch.from_numpy(candidates.astype(np.int64)).to(hidden.device)
        if hidden.is_cuda:
            ids = torch.from_numpy(lanes).to(hidden.device)
            sensors = np.concatenate((features[:, :3], features[:, DIM - MOTION : DIM + ACTIONS]), axis=1)
            state = torch.cat((hidden[0, ids], torch.from_numpy(sensors).to(hidden.device)), dim=1)
            values = scores[ids, 0, actions].cpu().numpy() * 0.07
        else:
            state = torch.from_numpy(
                np.concatenate((hidden[0].numpy()[lanes], features[:, :3], features[:, DIM - MOTION : DIM + ACTIONS]), axis=1)
            )
            values = scores.numpy()[lanes, 0, candidates] * 0.07
        roots = [memories[active[i]] for i in lanes]
        locations = np.asarray([m.position for m in roots])
        weight = np.ones(len(candidates))
        steps = imagined_steps(actor, model, state, actions, horizon, bool(min_confidence))
        for direction, rewards, terminal, confidence in host_steps(steps, hidden.is_cuda):
            if confidence is not None:
                np.logical_and.at(live, owners, confidence.astype(np.float64) >= min_confidence)
                if not live.any():
                    break
            used += live
            locations += MOVES[direction]
            for i, owner in enumerate(owners):
                if live[owner]:
                    novelty = 1 / (1 + roots[i].visits[tuple(locations[i])]) if direction[i] != 4 else 0
                    values[i] += weight[i] * (novelty + 0.1 * float(rewards[i]))
            weight *= 0.9 * (1 - terminal)
    start = 0
    for j, lane in enumerate(ready):
        memory = memories[active[lane]]
        memory.depths[int(used[j])] += 1
        if used[j]:
            selected = candidates[start + values[start : start + sizes[j]].argmax()]
            memory.changes += int(selected != slots[lane])
            slots[lane] = selected
        start += sizes[j]


def batch_rollout(
    actor: Any,
    model: Any,
    level: str,
    count: int,
    partition: str,
    offset: int,
    lanes: int,
    horizon: int,
    patience: int,
    min_confidence: float,
    *,
    trace: bool = False,
    group_search: bool = False,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Keep odometry and search history keyed by episode, independent of simulator lane reuse."""
    device = search_device(device, group_search)
    if model is not None:
        model = model.to(device)
    memories = [SearchMemory() for _ in range(count)]

    def control(active: list[int], x: np.ndarray, hidden: Any, scores: Any, slots: np.ndarray, previous: list[int]) -> None:
        ready = []
        for i, index in enumerate(active):
            memory = memories[index]
            if previous[i] >= 0:
                memory.observe(x[i, :DIM], previous[i])
            if memory.eligible(int(slots[i]), patience):
                ready.append(i)
        if ready and group_search and (len(ready) > 1 or device == "cuda"):
            grouped_search(actor, model, x, hidden, scores, slots, active, memories, ready, horizon, min_confidence)
            return
        for i in ready:
            memory = memories[active[i]]
            state = np.concatenate((hidden[0, i].numpy(), x[i, :3], x[i, DIM - MOTION : DIM + ACTIONS]))
            selected = choose(actor, model, state, scores[i], memory.visits, memory.position, horizon, min_confidence, memory.depths)
            memory.changes += int(selected != slots[i])
            slots[i] = selected

    report = rp.evaluate(
        actor,
        level,
        count,
        partition,
        lanes=lanes,
        offset=offset,
        trace=trace,
        device=device,
        batch_controller=control if model is not None else None,
    )
    episodes: list[dict[str, Any]] = report["episodes"]
    for row, memory in zip(episodes, memories, strict=True):
        del row["repeats"]
        row.update(searches=sum(memory.depths.values()), changes=memory.changes, depths=dict(memory.depths))
    return episodes


def compare(
    actor: Any,
    model: Any,
    *,
    count: int = 64,
    offset: int = 0,
    partition: str = "validation",
    horizon: int = 4,
    patience: int = 12,
    min_confidence: float = 0.0,
    lanes: int = 1,
    group_search: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    device = search_device(device, group_search)
    if not 1 <= lanes <= 256:
        raise ValueError("select 1..256 lanes")
    if partition not in ("validation", "test") or count < 1 or offset < 0 or offset + count > 1000:
        raise ValueError("select a seed range inside one 1000-world evaluation partition")
    if not 1 <= horizon <= 8 or patience < 1:
        raise ValueError("use 1..8 steps of lookahead and positive patience")
    if not 0 <= min_confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")
    start = (8000 if partition == "validation" else 9000) + offset
    pairs = []
    levels = {}
    for level in LEVELS:
        subset = []
        if lanes == 1 and not group_search:
            env = environment(level)
            for seed in range(start, start + count):
                a = rollout(actor, None, env, seed, horizon, patience)
                b = rollout(actor, model, env, seed, horizon, patience, min_confidence)
                subset.append(dict(level=level, greedy=a, lookahead=b))
        else:
            greedy, planned = [
                batch_rollout(
                    actor,
                    policy,
                    level,
                    count,
                    partition,
                    offset,
                    lanes,
                    horizon,
                    patience,
                    min_confidence,
                    group_search=group_search,
                    device=device,
                )
                for policy in (None, model)
            ]
            subset = [dict(level=level, greedy=a, lookahead=b) for a, b in zip(greedy, planned, strict=True)]
        levels[level] = summarize(subset)
        pairs.extend(subset)
    return dict(
        partition=partition,
        start=start,
        count=count,
        horizon=horizon,
        patience=patience,
        min_confidence=min_confidence,
        summary=summarize(pairs),
        levels=levels,
        pairs=pairs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "forecast", "compare"):
        sub = commands.add_parser(name)
        sub.add_argument("actor_path", type=Path)
        sub.add_argument("path", type=Path)
        if name == "train":
            for flag, default in (("start", 512), ("count", 128), ("epochs", 16), ("batch", 512), ("seed", 7)):
                sub.add_argument("--" + flag, type=int, default=default)
            sub.add_argument("--horizon", type=int, default=1, help="grow training depth by one per epoch up to this cap")
            sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        else:
            sub.add_argument("--count", type=int, default=16 if name == "forecast" else 64)
            sub.add_argument("--horizon", type=int, choices=range(1, 9), default=4)
            if name == "forecast":
                sub.add_argument(
                    "--stall-patience", type=int, help="use greedy validation traces and split forecast starts by search eligibility"
                )
                sub.add_argument("--offset", type=int, default=0)
            if name == "compare":
                sub.add_argument("--lanes", type=int, default=1)
                sub.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
                sub.add_argument("--group-search", action="store_true", help="batch eligible lookahead candidates across lanes")
                sub.add_argument("--min-confidence", type=float, default=0.0)
                sub.add_argument("--patience", type=int, default=12)
                sub.add_argument("--offset", type=int, default=0)
                sub.add_argument("--partition", choices=("validation", "test"), default="validation")
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        _torch().set_num_threads(1)
        if command == "train":
            result = train(**args)
        else:
            actor_path, path = args.pop("actor_path"), args.pop("path")
            actor, model = load(actor_path, path)
            if command == "forecast":
                patience = args["stall_patience"]
                if patience is not None and patience < 1:
                    raise ValueError("stall patience must be positive")
                start = 8000 + args["offset"]
                episodes = collect(actor, start, args["count"], validation=True, greedy=patience is not None)
                result = dict(
                    start=start,
                    count=args["count"],
                    stall_patience=patience,
                    predictions=forecast(model, episodes, args["horizon"], stall_patience=patience),
                )
            else:
                result = compare(actor, model, **args)
                result.update(
                    group_search=args["group_search"], lanes=args["lanes"], device=search_device(args["device"], args["group_search"])
                )
            result.update(actor_sha256=digest(actor_path), model_sha256=digest(path))
        print(json.dumps(result, indent=2))
    except (RuntimeError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
