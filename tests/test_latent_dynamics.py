from collections import Counter

import numpy as np
import pytest

from embodied_ai import latent_dynamics as ld

torch = pytest.importorskip("torch")
pytest.importorskip("sim_py")


def actor_file(path):
    torch.save(dict(format=ld.rp.FORMAT, model=ld.rp.build().state_dict()), path)
    return path


def test_training_pair_and_forecast(tmp_path):
    actor_path = actor_file(tmp_path / "policy.pt")
    path = tmp_path / "world.pt"
    info = ld.train(actor_path, path, count=1, epochs=1, batch=64)
    assert np.isfinite(info["loss"]).all()
    actor, model = ld.load(actor_path, path)
    episodes = ld.collect(actor, 8000, 1, validation=True)
    for data in episodes:
        np.testing.assert_array_equal(data[:-1, -ld.STATE :], data[1:, : ld.STATE])
        assert data[-1, ld.STATE + 2] == 1
        assert data[:-1, ld.STATE + 2].sum() == 0
    metrics = ld.forecast(model, episodes, 4)
    for depth, row in enumerate(metrics, 1):
        assert row["samples"] == sum(len(e) - depth + 1 for e in episodes)
        assert row["terminal_count"] == len(episodes)
        assert 0 <= row["crossing_accuracy"] <= 1
    with pytest.raises(ValueError, match="original"):
        ld.load(actor_file(tmp_path / "other.pt"), path)
    with pytest.raises(ValueError, match="separately"):
        ld.train(actor_path, actor_path)


def test_planning_respects_real_mask_and_does_not_mutate_state():
    actor, model = ld.rp.build(), ld.build()
    current = np.zeros(ld.STATE, dtype=np.float32)
    current[-ld.ACTIONS + 2] = 1
    before = current.copy()
    scores = torch.zeros((1, 1, ld.ACTIONS))
    scores[..., 0] = 1000
    with torch.inference_mode():
        assert ld.choose(actor, model, current, scores, Counter(), (0, 0), 4) == 2
    np.testing.assert_array_equal(current, before)


def test_disabled_lookahead_matches_gru_without_changing_policy():
    actor = ld.rp.build().eval()
    reference = ld.rp.evaluate(actor, "default", 1)["episodes"][0]
    row = ld.rollout(actor, ld.build(), ld.environment("default"), 8000, 4, 999)
    assert row["searches"] == row["changes"] == 0
    for name in ("seed", "ticks", "reward", "outcome"):
        assert row[name] == reference[name]


def test_partitions_and_bounds():
    with pytest.raises(ValueError):
        ld.collect(None, 7999, 2)
    with pytest.raises(ValueError):
        ld.collect(None, 9000, 1, validation=True)
    with pytest.raises(ValueError):
        ld.compare(None, None, offset=999, count=2)
    with pytest.raises(ValueError):
        ld.compare(None, None, horizon=9)
    with pytest.raises(ValueError):
        ld.forecast(None, [], 0)


def test_comparison_pairs_by_seed_and_bootstraps_whole_blocks():
    pairs = [
        dict(greedy=dict(seed=i, outcome="dead"), lookahead=dict(seed=i, outcome=outcome, searches=1, changes=1))
        for i in (8, 9)
        for outcome in ("escaped", "dead")
    ]
    summary = ld.summarize(pairs)
    assert summary["delta_ci95"] == [0.5, 0.5]
    assert summary["gained"] == 2
    pairs[0]["greedy"]["seed"] = 123
    with pytest.raises(ValueError, match="unpaired"):
        ld.summarize(pairs)
