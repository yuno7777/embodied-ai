import numpy as np
import pytest

from embodied_ai import spatial_evaluation as se

torch = pytest.importorskip("torch")
pytest.importorskip("sim_py")


def test_remember_blocked_route_then_reopen_and_clear_key():
    memory = se.MapMemory()
    x = np.zeros(se.rp.WIDTH, dtype=np.float32)
    grid = x[10:353].reshape(7, 49)
    grid[0, 24:27] = 1
    grid[4, 25] = 1
    grid[3, 26] = 1
    memory.record(x)
    assert (2, 0) in memory.items
    assert memory.route([2]) is None
    x[se.DIM + 2] = 1
    grid[4, 25] = 0.5
    grid[0, 26] = 0
    memory.record(x)
    assert memory.route([2]) == 2
    assert (2, 0) in memory.items
    assert memory.route([0]) is None
    memory.position = (2, 0)
    grid[3, 24] = 1
    x[se.DIM + 7] = 1
    memory.record(x)
    assert memory.keys == {(2, 0)}
    x[se.DIM + 7] = 0
    grid[3, 24] = 0
    memory.record(x)
    assert not memory.keys and (2, 0) not in memory.items
    assert not se.MapMemory().floor


def test_route_prefers_a_remembered_key_over_an_unvisited_cell():
    memory = se.MapMemory()
    memory.floor.update([(0, -1), (0, 1), (0, 2)])
    memory.keys.add((0, 2))
    assert memory.route([0, 1]) == 1
    memory.floor.remove((0, 1))
    assert memory.route([0, 1]) == 0


def test_holdouts_and_refilled_lanes_preserve_episode_results():
    assert set(se.HOLDOUTS).isdisjoint(se.LEVELS)
    actor = se.rp.build()
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor["policy"].bias[5] = 1
    serial = se.compare(actor, count=3, offset=1, lanes=1, holdout=True)
    assert serial == se.compare(actor, count=3, offset=1, lanes=2, holdout=True)
    assert len(serial["episodes"]) == 6
    audited = se.compare(actor, count=3, offset=1, lanes=2, holdout=True, audit_contacts=True)
    assert audited["comparisons"] == serial["comparisons"]
    for row in audited["episodes"]:
        for mode in ("greedy", "visits", "spatial"):
            hits = row[mode].pop("contacts")
            if hits:
                assert hits["verified_decisions"] == row[mode]["ticks"]
                assert len(hits["ticks"]) == len(hits["ticks_to_crossing"])
    assert audited["contacts"]["visits"]["total"] + audited["contacts"]["spatial"]["total"] > 0
    assert audited["episodes"] == serial["episodes"]
    for row in serial["episodes"]:
        assert row["level"] in se.HOLDOUTS
        assert row["greedy"]["seed"] == row["spatial"]["seed"] == row["visits"]["seed"]
        assert row["greedy"]["searches"] == 0
        assert row["spatial"]["searches"] > 0
        assert set(row["greedy"]["resources"]) == {"health", "energy", "hydration"}
    assert serial["failures"]["greedy"]["deaths"] == 6
    assert serial["comparisons"]["spatial_vs_visits"]["episodes"] == 6


def test_spatial_rejects_invalid_ranges():
    with pytest.raises(ValueError, match="validation"):
        se.compare(None, count=2, offset=999)
    with pytest.raises(ValueError, match="positive"):
        se.compare(None, patience=0)


def test_contact_replay_checks_decision_positions_and_terminal_crossing():
    class Replay:
        def reset(self, lanes, starts):
            self.tick = 0

        def step(self, actions):
            self.tick += 1
            return [(self.tick == 4, False)]

        def public_observation(self, lane):
            direction = {2: "east", 4: "north"}.get(self.tick)
            return se.json.dumps({"motion": {"contact": self.tick in (1, 3, 4), "crossed": direction}})

    path = [(0, 0), (0, 0), (1, 0), (1, 0)]
    trace = [2, 2, 0, 0]
    result = se.replay_contacts(Replay(), 42, trace, path, [1, 3])
    assert result == dict(ticks=[1, 3], ticks_to_crossing=[1, 1], verified_decisions=4)
    with pytest.raises(RuntimeError, match="odometry drift"):
        se.replay_contacts(Replay(), 42, trace, [(0, 0)] * 4, [1, 3])
    with pytest.raises(RuntimeError, match="contact mismatch"):
        se.replay_contacts(Replay(), 42, trace, path, [1])
    with pytest.raises(RuntimeError, match="terminal mismatch"):
        se.replay_contacts(Replay(), 42, trace[:-1], path[:-1], [1])
    with pytest.raises(ValueError, match="history"):
        se.replay_contacts(Replay(), 42, [], [], [])


def test_contact_summary_counts_unrecovered_contacts():
    rows = [
        dict(contacts=None, outcome="escaped"),
        dict(contacts=dict(ticks_to_crossing=[3, 4, None], verified_decisions=14), outcome="dead"),
    ]
    assert se.contact_summary(rows) == dict(episodes=1, escaped=0, total=3, within_three=1, never_crossed=1, verified_decisions=14)
