"""Compare first-search movement choices by replaying the same validation prefix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import latent_dynamics as ld
from .native_rollouts import Batch


def finish(actor: Any, env: Any, hidden: Any, action: int, tick: int) -> dict[str, Any]:
    """Execute one candidate, then continue greedily from the shared recurrent state."""
    while True:
        batch = Batch.unpack(env.step(np.array([action], dtype=np.int64)), ld.DIM)
        if batch.terminated[0] or batch.truncated[0]:
            return dict(ticks=tick, outcome=env.terminal_reasons()[0])
        scores, hidden, _ = ld.advance(actor, batch, action, hidden)
        action = int(scores.argmax().item())
        tick += 1


def episode(actor: Any, model: Any, env: Any, seed: int, patience: int, horizon: int, confidence: float) -> dict[str, Any]:
    memory = ld.SearchMemory()
    batch = Batch.unpack(env.reset([0], [(seed, [])]), ld.DIM)
    previous = hidden = None
    trace: list[int] = []
    with ld._torch().inference_mode():
        while True:
            scores, hidden, state = ld.advance(actor, batch, previous, hidden)
            slot = int(scores.argmax().item())
            if memory.eligible(slot, patience):
                break
            batch = Batch.unpack(env.step(np.array([slot], dtype=np.int64)), ld.DIM)
            trace.append(slot)
            if batch.terminated[0] or batch.truncated[0]:
                return dict(seed=seed, tick=None, outcome=env.terminal_reasons()[0])
            memory.observe(batch.features[0], slot)
            previous = slot
        # Select before evaluating alternatives. No replay outcome is a policy input.
        choice = ld.choose(actor, model, state, scores, memory.visits, memory.position, horizon, confidence, memory.depths)
        options: dict[int, Any] = {}
        for action in sorted({slot, *np.flatnonzero(batch.masks[0, :4]).tolist()}):
            start = Batch.unpack(env.reset([0], [(seed, trace)]), ld.DIM)
            if not np.array_equal(start.features, batch.features) or not np.array_equal(start.masks, batch.masks):
                raise RuntimeError(f"replay diverged at seed {seed}, tick {len(trace) + 1}")
            options[action] = finish(actor, env, hidden.clone(), action, len(trace) + 1)
        return dict(
            seed=seed,
            tick=len(trace) + 1,
            greedy=slot,
            selected=choice,
            depth=next(iter(memory.depths)),
            options=options,
            outcome=options[slot]["outcome"],
            selected_outcome=options[choice]["outcome"],
        )


def compare(
    actor: Any, model: Any, *, count: int = 64, offset: int = 0, patience: int = 12, horizon: int = 4, confidence: float = 0.8
) -> dict[str, Any]:
    if count < 1 or offset < 0 or offset + count > 1000:
        raise ValueError("use validation seeds 8000..8999")
    if patience < 1 or not 1 <= horizon <= 8 or not 0 <= confidence <= 1:
        raise ValueError("use positive patience, horizon 1..8 and confidence 0..1")
    rows = []
    for level in ld.LEVELS:
        env = ld.environment(level)
        for seed in range(8000 + offset, 8000 + offset + count):
            rows.append(dict(level=level, **episode(actor, model, env, seed, patience, horizon, confidence)))
    triggered = [r for r in rows if r["tick"] is not None]
    possible = [r for r in triggered if r["outcome"] != "escaped" and any(v["outcome"] == "escaped" for v in r["options"].values())]
    return dict(
        count=count,
        offset=offset,
        patience=patience,
        horizon=horizon,
        confidence=confidence,
        summary=dict(
            episodes=len(rows),
            triggered=len(triggered),
            changed=sum(r["greedy"] != r["selected"] for r in triggered),
            greedy_escapes=sum(r["outcome"] == "escaped" for r in rows),
            recoverable=len(possible),
            gained=sum(r["selected_outcome"] == "escaped" for r in possible),
            lost=sum(r["outcome"] == "escaped" and r["selected_outcome"] != "escaped" for r in triggered),
        ),
        episodes=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor_path", type=Path)
    parser.add_argument("model_path", type=Path)
    for key, default in (("count", 64), ("offset", 0), ("patience", 12), ("horizon", 4)):
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument("--confidence", type=float, default=0.8)
    args = vars(parser.parse_args())
    actor_path, model_path = args.pop("actor_path"), args.pop("model_path")
    try:
        ld._torch().set_num_threads(1)
        actor, model = ld.load(actor_path, model_path)
        report = compare(actor, model, **args)
        print(json.dumps(dict(actor_sha256=ld.digest(actor_path), model_sha256=ld.digest(model_path), **report), indent=2))
    except (RuntimeError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
