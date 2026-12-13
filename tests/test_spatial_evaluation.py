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
