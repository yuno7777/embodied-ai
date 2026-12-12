"""Run synchronized two-agent matches and export offline 3D replays."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .navigation import NavigationMap, Point
from .train_navigation import challenge


def remember(path: Path, memory: NavigationMap) -> None:
    """Retain only publicly explored static geometry. Locked gates reset each episode."""
    floor = memory.floor.copy()
    for name in ("service_door", "vault_door", "exit"):
        if name in memory.landmarks:
            floor.discard(memory.landmarks[name])
    data = dict(seen=sorted(memory.seen), floor=sorted(floor), landmarks=memory.landmarks)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(data, tmp)
    pending = Path(tmp.name)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def recall(path: Path) -> NavigationMap:
    memory = NavigationMap()
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        memory.seen.update((x, y) for x, y in data["seen"])
        memory.floor.update((x, y) for x, y in data["floor"])
        memory.landmarks.update({name: (x, y) for name, (x, y) in data["landmarks"].items()})
    return memory


def point(pos: dict[str, int]) -> Point:
    return pos["x"], pos["y"]


def frame(state: dict[str, Any], action: str) -> dict[str, Any]:
    agent = state["agent"]
    return dict(
        pos=point(agent["position"]),
        health=agent["health"],
        energy=agent["energy"],
        keys=agent["inventory"],
        opened=[d["id"] for d in state["doors"] if d["open"]],
        active=state["hazards"][0]["active"],
        result=state["terminal_reason"],
        action=action,
        **({"motion": state["motion"]} if "motion" in state else {}),
    )


def match(seed: int, level: str, mode: str, memory_dir: Path | None = None, *, physics: bool = False) -> dict[str, Any]:
    from sim_py import PyArena

    if mode not in ("team", "race") or not 0 <= seed < 8000:
        raise ValueError("use team or race and a training seed in 0..7999")
    config = challenge(level)
    if config is None:
        config = dict(generator_version=1, min_width=11, max_width=17, min_height=7, max_height=11, max_attempts=16)
    args = (seed, json.dumps(config), mode == "team")
    game = PyArena(*args, physics=True) if physics else PyArena(*args)
    commands = []
    initial = json.loads(game.snapshot())
    world = initial["states"][0]
    # Keep player, mode and world namespaces separate. No cache in evaluation.
    # The generator prefixes the digest with "fnv1a64:", which is invalid on Windows.
    world_id = initial["hash"].replace(":", "-")
    if physics:
        world_id += "-motion-v1"
    paths = [memory_dir / f"{world_id}-{mode}-{i}.json" for i in range(2)] if memory_dir else []
    maps = [recall(p) for p in paths] if paths else [NavigationMap(), NavigationMap()]
    remembered = [len(m.seen) for m in maps]
    frames = [[frame(s, "Ready") for s in initial["states"]]]
    previous: list[int | None] = [None, None]
    preferences = [np.array([1, -1, 0.5, 0]), np.array([-1, 1, 0, 0.5])]
    while not all(f["result"] for f in frames[-1]):
        observations = json.loads(game.observe())
        actions: list[dict[str, Any] | None] = []
        labels = []
        for i, m in enumerate(maps):
            if frames[-1][i]["result"]:
                actions.append(None)
                labels.append("Finished")
                continue
            obs = observations[i]
            m.observe(obs, previous[i])
            slot = m.plan(obs, preferences[i])
            previous[i] = slot
            req = m.action(obs, slot)
            actions.append(req.model_dump(exclude_none=True))
            labels.append(f"{req.type} {req.direction or req.target_id or req.item_id or ''}".replace("_", " ").strip())
        if physics:
            commands.append(actions)
        game.step(json.dumps(actions))
        states = json.loads(game.snapshot())["states"]
        frames.append([frame(state, label) for state, label in zip(states, labels, strict=True)])
        if mode == "team":
            # Share only reported landmarks and door states, never observer snapshots.
            for src, dst in ((0, 1), (1, 0)):
                maps[dst].seen.update(maps[src].seen)
                maps[dst].floor.update(maps[src].floor)
                maps[dst].landmarks.update(maps[src].landmarks)
                maps[dst].opened.update(maps[src].opened)
                for door in maps[dst].opened:
                    maps[dst].floor.add(maps[dst].landmarks[door])
    for path, m in zip(paths, maps, strict=False):
        remember(path, m)
    times = [next((j for j, f in enumerate(frames) if f[i]["result"] == "escaped"), None) for i in range(2)]
    if mode == "team":
        outcome = "Team escaped" if all(times) else "Team incomplete"
    elif times[0] == times[1]:
        outcome = "Draw" if times[0] else "No escape"
    else:
        outcome = "Amber wins" if (times[0] or float("inf")) < (times[1] or float("inf")) else "Azure wins"
    return dict(
        mode=mode,
        level=level,
        seed=seed,
        remembered=remembered,
        times=times,
        outcome=outcome,
        frames=frames,
        width=world["width"],
        height=world["height"],
        walls=[point(p) for p in world["walls"]],
        doors={d["id"]: point(d["position"]) for d in world["doors"]},
        keys={k["id"]: point(k["position"]) for k in world["items"] if k["type"] == "key"},
        hazard=point(world["hazards"][0]["position"]),
        **(dict(terrain=json.loads(game.terrain()), commands=commands, physics_version=1, config=config) if physics else {}),
    )


def export(matches: list[dict[str, Any]], path: Path) -> None:
    template = Path(__file__).with_name("arena.html").read_text(encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__MATCHES__", json.dumps(matches, separators=(",", ":")).replace("<", r"\u003c")), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--level", choices=("default", "service", "vault", "cycling"), default="cycling")
    parser.add_argument("--mode", choices=("team", "race", "both"), default="both")
    parser.add_argument("--physics", action="store_true", help="Enable momentum, terrain, rain and day/night vision")
    parser.add_argument("--memory-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/exports/arena.html"))
    args = parser.parse_args()
    modes = ("team", "race") if args.mode == "both" else (args.mode,)
    matches = [match(args.seed, args.level, m, args.memory_dir, physics=args.physics) for m in modes]
    export(matches, args.output)
    for result in matches:
        print(result["mode"], result["outcome"], result["times"], "recalled cells", result["remembered"])


if __name__ == "__main__":
    main()
