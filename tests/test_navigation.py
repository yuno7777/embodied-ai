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
    before = path.read_bytes()
    report = evaluate_navigation(path, native=[native], count=2)
    assert path.read_bytes() == before
    rows = report["results"]
    assert set(rows) == {"map", "hybrid", "recurrent", "masked_random", "scripted", "dqn"}
    for row in rows.values():
        assert row["seeds"] == [8000, 8001]
        assert 0 <= row["wait_rate"] <= 1
        assert sum(row["action_counts"].values()) == sum(e["steps"] for e in row["episode_results"])
    assert rows["map"]["success_rate"] == 1
    assert rows["map"]["wait_rate"] == 0
    assert rows["hybrid"]["success_rate"] == 1
