import numpy as np
import pytest

from embodied_ai.eval_navigation import Navigator, evaluate_navigation
from embodied_ai.navigation import NavigationMap
from embodied_ai.train_navigation import demonstration, train_navigation


def test_odometry_collision_and_episode_reset():
    nav = Navigator("map")
    obs = {"recent_events": ["Movement completed.", "Movement blocked."], "agent": {"inventory": []}, "visible_cells": []}
    nav.memory.observe(obs, 2)
    assert nav.memory.pose == (0, 0)
    obs["recent_events"].reverse()
    nav.memory.observe(obs, 2)
    assert nav.memory.pose == (1, 0)
    nav.previous = 2
    nav.hidden = object()
    nav.reset(9123)
    assert nav.hidden is nav.previous is None
    assert not nav.memory.visits
    assert nav.memory.pose == (0, 0)


def test_planner_favors_low_risk_moves_and_respects_public_masks():
    mem = NavigationMap()
    mem.floor = {(x, y) for x in range(3) for y in range(2)}
    mem.hazards.add((1, 0))
    mem.key = (2, 0)
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0])
    scores = np.zeros(9)
    scores[2] = 1000
    assert mem.plan({}, scores, mask=mask) == 1
    mask[1] = 0
    assert mem.plan({}, mask=mask) == 2
    mask[2] = 0
    assert mem.plan({}, mask=mask) == 5


def test_partition_checks_before_loading_or_generating(tmp_path):
    for seed in [-1, 8000, 9000]:
        with pytest.raises(ValueError, match="training seeds"):
            demonstration(None, seed)
    path = tmp_path / "weights.pt"
    with pytest.raises(ValueError, match="8000"):
        train_navigation(path, episodes=2667)
    for partition, count in [("train", 10), ("validation", 1001), ("test", 0)]:
        with pytest.raises(ValueError, match="held-out"):
            evaluate_navigation(path, partition=partition, count=count)


def test_curriculum_restart_and_frozen_evaluation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("sim_py")
    from embodied_ai import train_navigation as trainer
    from embodied_ai.train_native import TrainConfig, train

    settings = dict(episodes=3, epochs=1, batch=2, device="cpu", seed=7998)
    path = tmp_path / "full.pt"
    history = train_navigation(path, **settings)
    assert [s["stage"] for s in history] == ["small", "medium", "default"]
    assert len({seed for s in history for seed in s["seeds"] if 0 <= seed < 8000}) == 9
    assert all(np.isfinite(s["final_loss"]) and s["successes"] > 0 for s in history)

    interrupted = tmp_path / "resume.pt"
    original = trainer._save

    def interrupt(path, payload):
        original(path, payload)
        raise InterruptedError

    with monkeypatch.context() as mp:
        mp.setattr(trainer, "_save", interrupt)
        with pytest.raises(InterruptedError):
            train_navigation(interrupted, **settings)
    with pytest.raises(ValueError, match="settings"):
        train_navigation(interrupted, resume=True, **{**settings, "seed": 33})
    assert train_navigation(interrupted, resume=True, **settings) == history
    a, b = [torch.load(p, weights_only=True, map_location="cpu") for p in [path, interrupted]]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())

    native = tmp_path / "dqn.pt"
    train(TrainConfig(envs=4, batch=4, capacity=16, device="cpu"), 16, checkpoint=native)
    from embodied_ai.finetune_navigation import finetune

    before = path.read_bytes()
    tuned = tmp_path / "tuned.pt"
    with pytest.raises(ValueError):
        finetune(path, path)
    with pytest.raises(ValueError):
        finetune(path, tuned, start=7999, episodes=2)
    run = finetune(path, tuned, episodes=1)
    assert run["env_steps"] > 0 and np.isfinite(run["mean_loss"])
    updated = torch.load(tuned, weights_only=True, map_location="cpu")
    assert not torch.equal(updated["model"]["pi_head.weight"], a["model"]["pi_head.weight"])
    report = evaluate_navigation(path, native=[native], count=2)
    assert path.read_bytes() == before
    rows = report["results"]
    assert set(rows) == {"map", "hybrid", "recovery", "recurrent", "masked_random", "scripted", "dqn"}
    for row in rows.values():
        assert row["seeds"] == [8000, 8001]
        assert 0 <= row["wait_rate"] <= 1
        assert sum(row["action_counts"].values()) == sum(e["steps"] for e in row["episode_results"])
    assert rows["map"]["success_rate"] == 1
    assert rows["map"]["wait_rate"] == 0
    assert rows["hybrid"]["success_rate"] == 1


@pytest.mark.parametrize("level", ["default", "service", "vault", "cycling"])
def test_lock_chain_and_hazard_schedule(level):
    pytest.importorskip("sim_py")
    from embodied_ai.fast_env import FastEmbodiedEnv
    from embodied_ai.train_navigation import challenge

    with FastEmbodiedEnv(generator_config=challenge(level)) as env:
        obs, meta = env.reset(seed=42)
        changes = meta["world_manifest"]["scenario"]["perturbations"]
        assert (len(changes) > 1) == (level == "cycling")
        nav = Navigator("map")
        opened = []
        for _ in range(300):
            action = nav.act(obs)
            if action.type == "open":
                opened.append(action.target_id)
            obs, _, term, trunc, info = env.step(action)
            assert info["action_valid"]
            if term or trunc:
                break
        assert info["terminal_reason"] == "escaped"
        assert opened == {"default": ["exit"], "service": ["service_door", "exit"]}.get(level, ["service_door", "vault_door", "exit"])


def test_guard_skips_invalid_interactions_and_targets_correct_door():
    mem = NavigationMap()
    obs = {
        "agent": {"inventory": []},
        "allowed_action_types": ["open", "use_item", "wait"],
        "visible_cells": [
            {
                "terrain": "floor",
                "relative_position": {"x": 1, "y": 0},
                "entities": [
                    {"type": "door", "state": "locked", "id": "exit"},
                    {"type": "container", "state": "open", "id": "supply_case"},
                ],
            }
        ],
    }
    mem.observe(obs)
    assert not mem.mask(obs)[6]
    obs["agent"]["inventory"].append("exit_key")
    mem.observe(obs)
    assert mem.mask(obs)[6] and not mem.mask(obs)[8]
    assert mem.action(obs, 6).target_id == "exit"
    obs["visible_cells"][0]["entities"][0]["state"] = "open"
    mem.observe(obs)
    assert not mem.mask(obs)[6]


def test_arena_team_race_memory_and_export(tmp_path):
    pytest.importorskip("sim_py")
    from embodied_ai.arena import export, match

    with pytest.raises(ValueError):
        match(8000, "cycling", "team", tmp_path)
    team = match(43, "cycling", "team", tmp_path)
    race = match(43, "cycling", "race", tmp_path)
    warm = match(43, "cycling", "team", tmp_path)
    assert team["remembered"] == race["remembered"] == [0, 0]
    assert min(warm["remembered"]) > 0
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 4 and all(":" not in f.name for f in files)
    assert all(not f["keys"] for f in warm["frames"][0])
    assert team["outcome"] == "Team escaped"
    assert all(a["keys"] == b["keys"] and a["opened"] == b["opened"] for a, b in team["frames"])
    assert any(a["keys"] != b["keys"] for a, b in race["frames"])
    assert race == match(43, "cycling", "race")
    html = tmp_path / "viewer.html"
    export([team, race], html)
    text = html.read_text(encoding="utf-8")
    assert "__MATCHES__" not in text and "Team escaped" in text and "<canvas" in text


def test_arena_rejects_invalid_pair_before_stepping():
    import json

    sim_py = pytest.importorskip("sim_py")
    from embodied_ai.train_navigation import challenge

    game = sim_py.PyArena(0, json.dumps(challenge("service")), True)
    before = game.snapshot()
    with pytest.raises(ValueError):
        game.step('[{"type":"wait"},null]')
    assert before == game.snapshot()


def test_recovery_only_intervenes_after_stalling():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sim_py")
    from embodied_ai.fast_env import FastEmbodiedEnv

    class Stalled:
        def predict(self, *_):
            logits = torch.zeros(1, 1, 9)
            logits[..., 5] = 1
            return logits, None, None, None

    nav = Navigator("recovery", Stalled())
    with FastEmbodiedEnv() as env:
        obs, _ = env.reset(seed=42)
        for _ in range(5):
            assert nav.act(obs).type == "wait"
        assert nav.act(obs).type == "move"
        assert nav.interventions == 1
        nav.reset()
        assert nav.interventions == nav.stalled == nav.rescue_steps == 0
