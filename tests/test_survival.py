import numpy as np
import pytest

from embodied_ai import survival as sv

torch = pytest.importorskip("torch")
native = pytest.importorskip("sim_py")


def test_refill_is_once_per_lane_and_replayable():
    standard = sv.rp.environment("wide")
    extended = sv.rp.environment("wide", evaluation_refill=50)
    for env in (standard, extended):
        env.reset([0], [(8064, [])])
        with pytest.raises(ValueError, match="completed"):
            env.survival_events(0)
    wait = np.array([5], dtype=np.int64)
    for _ in range(99):
        np.testing.assert_array_equal(standard.step(wait), extended.step(wait))
    original = standard.step(wait)[0]
    treated = extended.step(wait)[0]
    assert original[2] == 0 and treated[2] == pytest.approx(0.50)
    assert treated[0] > original[0]
    replayed = extended.reset([0], [(8064, [5] * 100)])[0]
    np.testing.assert_array_equal(treated[:-3], replayed[:-3])
    assert extended.step(wait)[0, 2] == pytest.approx(0.49)
    with pytest.raises(ValueError, match="refill"):
        native.PyEncodedVecEnv(1, evaluation_refill=50)
    with pytest.raises(ValueError, match="refill"):
        sv.compare(None, refill=100)


def test_repeated_crossings_and_collisions():
    p = sv.Progress()
    motion = np.zeros(len(sv.MOTION_FEATURES))
    motion[7] = 1
    p.observe(motion, 2)
    assert p.contacts == 1 and p.cell == (0, 0) and p.longest_idle == 1
    for direction in [2, 3] * 3:
        motion.fill(0)
        motion[8 + direction] = 1
        p.observe(motion, direction)
    assert p.loops == 1 and len(p.seen) == 2
    motion.fill(0)
    p.observe(motion, 7)
    assert p.idle == 0 and p.route == [p.cell]


def test_survival_is_paired_across_refills_and_lane_reuse(monkeypatch):
    model = sv.rp.build()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model["policy"].bias[5] = 1
    monkeypatch.setattr(sv, "HOLDOUTS", ("wide",))
    result = sv.compare(model, holdout=True, count=3, offset=64, lanes=2)
    serial = sv.compare(model, holdout=True, count=3, offset=64, lanes=1)
    assert result == dict(serial, lanes=2)
    assert result["extended"]["survived_past_149"] == 3
    for pair in result["pairs"]:
        a, b = pair["baseline"], pair["extended"]
        assert b["ticks"] - a["ticks"] == 50
        assert b["dehydration_ticks"] == a["dehydration_ticks"] == 50
        assert not a["truncated"] and b["opens"] == []
        assert a["visited_cells"] == 1 and a["loops"] == 0


def test_divergent_prefix_is_rejected(monkeypatch):
    def mismatched(*args):
        return [dict(seed=8000, trace=[args[5]])]

    monkeypatch.setattr(sv, "run_arm", mismatched)
    with pytest.raises(ValueError, match="divergence"):
        sv.compare(None, count=1)


def test_water_is_optional_and_requires_two_actions():
    standard = sv.rp.environment("wide")
    water = sv.rp.environment("wide", water_actions=True)
    index = sv.rp.DIM + 8
    before = standard.reset([0], [(8576, [1, 1])])[0]
    after = water.reset([0], [(8576, [1, 1])])[0]
    assert not before[index] and after[index]
    np.testing.assert_array_equal(np.delete(before, index), np.delete(after, index))
    with pytest.raises(ValueError):
        standard.step(np.array([8], dtype=np.int64))
    take = np.array([8], dtype=np.int64)
    picked = water.step(take)[0]
    assert picked[index] and picked[2] < after[2]
    for _ in range(18):
        row = water.step(np.array([5], dtype=np.int64))[0]
    assert row[2] == pytest.approx(0.79)
    drank = water.step(take)[0]
    assert drank[2] == pytest.approx(0.98)
    assert not drank[index]
    restored = water.reset([0], [(8576, [1, 1, 8] + [5] * 18 + [8])])[0]
    np.testing.assert_array_equal(restored[:-3], drank[:-3])
    with pytest.raises(ValueError, match="refill"):
        native.PyEncodedVecEnv(1, physics=True, key_actions=True, evaluation_refill=20, water_actions=True)
    with pytest.raises(ValueError, match="either"):
        sv.compare(None, water=True, refill=20)


def test_water_uses_real_pickup_and_preserves_policy_mask(monkeypatch):
    actor = sv.rp.build()
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor["policy"].bias[1] = 1
        actor["policy"].bias[8] = 10
    monkeypatch.setattr(sv, "HOLDOUTS", ("wide",))
    result = sv.compare(actor, count=1, offset=576, water=True, holdout=True)
    row = result["pairs"][0]["extended"]
    assert row["water_ticks"] == [3, 21]
    assert row["water_pickups"] == [3]
    assert row["drinks"] == [21]
    assert 3 not in row["pickups"]
    assert result["refill"] is None
    assert result["drink_at"] == 80 and not result["pickup_only"]
    for threshold in (50, 0, None):
        report = sv.compare(actor, count=1, offset=576, water=True, holdout=True, drink_at=threshold, pickup_only=threshold is None)
        extended = report["pairs"][0]["extended"]
        assert extended["water_pickups"] == [3]
        expected = [] if threshold is None else [101 - threshold]
        assert extended["drinks"] == expected
        assert extended["water_ticks"] == [3, *expected]
        assert report["drink_at"] == threshold
        assert report["pickup_only"] == (threshold is None)
        assert report["pairs"][0]["baseline"] == result["pairs"][0]["baseline"]


@pytest.mark.parametrize(
    "options",
    [
        {"pickup_only": True},
        {"drink_at": 0},
        {"water": True, "drink_at": -1},
        {"water": True, "drink_at": 81},
        {"water": True, "drink_at": 0, "pickup_only": True},
    ],
)
def test_invalid_timing_options(options):
    with pytest.raises(ValueError, match="pickup-only"):
        sv.compare(None, **options)
