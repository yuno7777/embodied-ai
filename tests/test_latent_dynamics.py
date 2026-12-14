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


def test_sequence_loss_stops_terminal_lanes_and_backpropagates():
    model = ld.build()
    rows = torch.zeros((4, 2 * ld.STATE + 3))
    rows[:, ld.STATE + 2] = torch.tensor([1, 0, 0, 1])
    calls = []
    model.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[0]))
    loss = ld.sequence_loss(model, rows, torch.tensor([0, 1]), 4)
    assert calls == [2, 1, 1]
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match="terminal"):
        ld.fit([rows.numpy()], 1, 2, 7, "cpu")
    _, history = ld.fit([rows[:1].numpy(), rows[1:].numpy()], 3, 4, 7, "cpu", 3)
    assert len(history) == 3 and np.isfinite(history).all()


def test_training_predictions_match_hard_inference_with_gradients():
    output = torch.randn(8, ld.STATE + 23, requires_grad=True)
    state = ld.training_state(output)
    torch.testing.assert_close(state, ld.decode(output.detach())[0])
    state.sum().backward()
    assert output.grad[:, ld.CROSS : ld.CROSS + 4].abs().sum() > 0
    assert output.grad[:, ld.STATE - ld.ACTIONS : ld.STATE].abs().sum() > 0


def test_adaptive_search_uses_common_prefix_and_falls_back():
    current = np.ones(ld.STATE, dtype=np.float32)
    scores = torch.zeros((1, 1, ld.ACTIONS))
    scores[..., 5] = 2
    actor = ld.rp.build()
    depths = Counter()

    def uncertain(inputs):
        return torch.zeros(len(inputs), ld.STATE + 23)

    def one_step(inputs):
        output = uncertain(inputs)
        if not depths:
            output[:, ld.STATE] = 12
            depths["called"] = 1
        return output

    with torch.inference_mode():
        assert ld.choose(actor, uncertain, current, scores, Counter(), (0, 0), 4, 0.8, depths) == 5
        assert depths == {0: 1}
        depths.clear()
        assert ld.choose(actor, one_step, current, scores, Counter(), (0, 0), 4, 0.8, depths) in range(4)
        assert depths[1] == 1
    with pytest.raises(ValueError, match="confidence"):
        ld.compare(None, None, min_confidence=float("nan"))
    with pytest.raises(ValueError, match="horizon"):
        ld.train(None, None, horizon=9)


@pytest.mark.parametrize("confidence", [0.0, 0.8])
def test_batched_search_preserves_traces_across_lane_reuse(confidence):
    torch.manual_seed(7)
    actor, model = ld.rp.build().eval(), ld.build().eval()
    with torch.no_grad():
        for param in actor.parameters():
            param.zero_()
        actor["policy"].bias[5] = 1
    env = ld.environment("cycling")
    expected = [ld.rollout(actor, model, env, seed, 2, 8, confidence, trace=True) for seed in range(8031, 8034)]
    actual = ld.batch_rollout(actor, model, "cycling", 3, "validation", 31, 2, 2, 8, confidence, trace=True)
    grouped = ld.batch_rollout(actor, model, "cycling", 3, "validation", 31, 2, 2, 8, confidence, trace=True, group_search=True)
    assert grouped == expected
    assert actual == expected
    assert all(row["searches"] > 0 for row in actual)
    assert all(len(row["trace"]) == row["ticks"] for row in actual)


def test_batch_comparison_keeps_paired_seed_offsets(monkeypatch):
    monkeypatch.setattr(ld, "LEVELS", ("default",))
    actor, model = ld.rp.build().eval(), ld.build().eval()
    args = dict(count=3, offset=997, partition="validation", patience=999)
    assert ld.compare(actor, model, **args) == ld.compare(actor, model, lanes=2, **args)
    for lanes in (0, 257):
        with pytest.raises(ValueError, match="lanes"):
            ld.compare(actor, model, lanes=lanes)


def test_episode_memory_keeps_odometry_local():
    a, b = ld.SearchMemory(), ld.SearchMemory()
    features = np.zeros(ld.DIM)
    features[-ld.MOTION + 8] = 1
    a.observe(features, 0)
    assert a.position == (0, -1) and a.stalled == 0
    features.fill(0)
    a.observe(features, 5)
    assert a.stalled == 1 and a.visits[a.position] == 2
    a.observe(features, 6)
    assert a.stalled == 0
    assert b.position == (0, 0) and b.visits == {(0, 0): 1}


def test_reliability_uses_mask_head_and_excludes_terminal_and_forced_wait():
    output = torch.zeros(2, ld.STATE + 23)
    target = torch.zeros(2, ld.STATE)
    target[0, -ld.ACTIONS :] = 1
    output[0, ld.STATE - ld.ACTIONS : ld.STATE] = 100
    output[0, ld.STATE - ld.ACTIONS + 5] = -100
    output[:, ld.STATE + 1 :] = -100
    output[0, ld.CROSS] = 100
    output[1, ld.CROSS + 1] = 100
    live = torch.tensor([True, False])
    metrics = ld.reliability(output, torch.tensor([0, 0]), target, live)
    assert metrics["mask_samples"] == ld.ACTIONS - 1
    assert metrics["mask_brier"] == metrics["mask_ece"] == 0
    assert metrics["confident_samples"] == 2
    assert metrics["confident_accuracy"] == metrics["crossing_ece"] == 0.5
    empty = ld.reliability(torch.zeros_like(output), torch.tensor([0, 0]), target, torch.zeros_like(live))
    assert empty["confident_samples"] == empty["mask_samples"] == 0
    assert empty["confident_accuracy"] is empty["mask_ece"] is empty["mask_brier"] is None


def test_calibration_is_weighted_and_includes_boundary_probabilities():
    probabilities = torch.tensor([0.0, 0.51, 0.59, 1.0])
    outcomes = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert ld.calibration_error(probabilities, outcomes) == pytest.approx(1.1 / 4)
    with pytest.raises(ValueError, match="probability"):
        ld.calibration_error(torch.tensor([float("nan")]), torch.ones(1))


def test_forecast_rejects_missing_or_early_episode_boundaries():
    trajectory = np.zeros((3, 2 * ld.STATE + 3), dtype=np.float32)
    with pytest.raises(ValueError, match="terminal"):
        ld.forecast(None, [trajectory], 2)
    trajectory[1:, ld.STATE + 2] = 1
    with pytest.raises(ValueError, match="terminal"):
        ld.forecast(None, [trajectory], 2)


def test_stalled_forecast_tracks_starts_across_depth_and_resets():
    episode = np.zeros((5, 2 * ld.STATE + 3), dtype=np.float32)
    episode[:, ld.STATE] = 5
    episode[-1, ld.STATE + 2] = 1
    short = episode[-2:].copy()
    episodes = [episode, short]
    np.testing.assert_array_equal(ld.stalled_starts(episodes, 2), [False, False, True, True, True, False, False])
    model = ld.build().eval()
    ordinary = ld.forecast(model, episodes, 4)
    grouped = ld.forecast(model, episodes, 4, stall_patience=2)
    assert [r["stalled"]["samples"] for r in grouped] == [3, 2, 1, 0]
    assert grouped[-1]["stalled"] == {"samples": 0}
    for full, split in zip(ordinary, grouped, strict=True):
        assert split["stalled"]["samples"] + split["other"]["samples"] == full["samples"]
        assert all(split[key] == value for key, value in full.items())
    with pytest.raises(ValueError, match="patience"):
        ld.forecast(model, episodes, 1, stall_patience=0)


def test_stall_classification_respects_interactions_and_public_crossings():
    rows = np.zeros((9, 2 * ld.STATE + 3), dtype=np.float32)
    rows[:, ld.STATE] = [5, 5, 6, 5, 7, 5, 0, 5, 5]
    rows[6, -ld.STATE + ld.CROSS] = 1
    rows[-1, ld.STATE + 2] = 1
    np.testing.assert_array_equal(ld.stalled_starts([rows], 1), [False, True, False, False, False, False, True, False, True])


def test_first_search_replay_checks_greedy_branch_and_legal_candidates(monkeypatch):
    from embodied_ai import search_replay as replay

    actor = ld.rp.build()
    model = ld.build()
    with torch.no_grad():
        for p in actor.parameters():
            p.zero_()
        actor["policy"].bias[5] = 1
        for p in model.parameters():
            p.zero_()
    monkeypatch.setattr(ld, "LEVELS", ("default",))
    report = replay.compare(actor, model, count=1, offset=5, patience=2)
    row = report["episodes"][0]
    assert row["seed"] == 8005 and row["tick"] == 3
    assert row["selected"] == row["greedy"] == 5 and row["depth"] == 0
    env = ld.environment("default")
    start = env.reset([0], [(8005, [5, 5])])[0]
    assert set(row["options"]) == {5, *np.flatnonzero(start[ld.DIM : ld.DIM + 4])}
    baseline = ld.rollout(actor, None, env, 8005, 4, 2)
    assert row["options"][5] == dict(ticks=baseline["ticks"], outcome=baseline["outcome"])
    assert report["summary"]["gained"] == report["summary"]["lost"] == 0
    no_search = replay.compare(actor, model, count=1, offset=5, patience=5000)
    assert no_search["summary"]["triggered"] == 0
    assert no_search["episodes"][0]["outcome"] == baseline["outcome"]


@pytest.mark.parametrize(
    "opts", [dict(count=0), dict(offset=-1), dict(count=2, offset=999), dict(patience=0), dict(horizon=9), dict(confidence=float("nan"))]
)
def test_search_replay_rejects_invalid_settings(opts):
    from embodied_ai import search_replay as replay

    with pytest.raises(ValueError):
        replay.compare(None, None, **opts)


def test_search_sweep_reuses_only_greedy_prefixes(monkeypatch):
    from embodied_ai import search_replay as replay

    actor = ld.rp.build()
    model = ld.build()
    with torch.no_grad():
        for param in actor.parameters():
            param.zero_()
        actor["policy"].bias[5] = 1
    monkeypatch.setattr(ld, "LEVELS", ("default",))

    def compare(triggers):
        return replay.compare(actor, model, count=1, offset=5, patience=2, confidence=0, triggers=triggers)

    first = compare(None)
    sweep = compare([3, 1, 999])["comparisons"]
    assert [s["trigger"] for s in sweep] == [1, 3, 999]
    assert sweep[0]["episodes"] == first["episodes"]
    assert sweep[1] == compare([3])["comparisons"][0]
    rows = [s["episodes"][0] for s in sweep]
    assert [r["tick"] for r in rows] == [3, 5, None]
    assert rows[0]["selected"] != rows[0]["greedy"] == 5
    assert rows[0]["options"][5] == rows[1]["options"][5]
    assert rows[0]["outcome"] == rows[-1]["outcome"]
    for invalid in ([], [0], [1, 1], [-1, 2]):
        with pytest.raises(ValueError, match="trigger"):
            compare(invalid)


def test_grouped_search_stops_only_the_uncertain_lane_and_handles_empty_roots():
    actor = ld.rp.build().eval()
    x = np.zeros((3, ld.rp.WIDTH), dtype=np.float32)
    x[0, ld.DIM : ld.DIM + 2] = 1
    x[1, ld.DIM + 3] = 1
    hidden = torch.zeros((1, 3, ld.HIDDEN))
    scores = torch.zeros((3, 1, ld.ACTIONS))
    scores[:, :, 5] = 1
    slots = np.array([5, 5, 5])
    memories = [ld.SearchMemory() for _ in range(4)]
    calls = []

    def dynamics(inputs):
        calls.append(len(inputs))
        output = torch.zeros(len(inputs), ld.STATE + 23)
        output[:, ld.STATE] = 12
        output[0, ld.STATE] = 0
        return output

    with torch.inference_mode():
        ld.grouped_search(actor, dynamics, x, hidden, scores, slots, [3, 0, 2], memories, [0, 1, 2], 3, 0.8)
    assert slots.tolist() == [5, 3, 5]
    assert [m.depths for m in memories] == [{3: 1}, {}, {0: 1}, {0: 1}]
    assert [m.changes for m in memories] == [1, 0, 0, 0]
    assert len(calls) == 3 and calls[0] == 3


@pytest.mark.parametrize("adaptive", [False, True])
def test_packed_predictions_match_streaming_decode(adaptive):
    torch.manual_seed(117)
    actor, model = ld.rp.build().eval(), ld.build().eval()
    state = torch.randn(7, ld.STATE)
    actions = torch.arange(7) % 4
    with torch.inference_mode():
        results = [list(ld.host_steps(ld.imagined_steps(actor, model, state, actions, 4, adaptive), packed)) for packed in (False, True)]
        assert len(results[0]) == 4
        for direct, packed in zip(*results, strict=True):
            for a, b in zip(direct, packed, strict=True):
                np.testing.assert_array_equal(a, b)
            assert (packed[3] is not None) == adaptive


def test_grouped_search_auto_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert ld.search_device("auto", True) == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        ld.compare(None, None, device="cuda", group_search=True)
    with pytest.raises(ValueError, match="group-search"):
        ld.compare(None, None, device="cuda")
    with pytest.raises(ValueError, match="select"):
        ld.compare(None, None, device="invalid")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_grouped_cuda_rollout_matches_cpu_with_lane_refill():
    actor, model = ld.rp.build().eval(), ld.build().eval()
    with torch.no_grad():
        for param in [*actor.parameters(), *model.parameters()]:
            param.zero_()
        actor["policy"].bias[5] = 1
        model[-1].bias[ld.STATE] = 12
    options = dict(trace=True, group_search=True)
    args = (actor, model, "cycling", 3, "validation", 31, 2, 2, 4, 0.8)
    reference = ld.batch_rollout(*args, device="cpu", **options)
    assert any(r["depths"].get(2) for r in reference)
    assert ld.batch_rollout(*args, device="auto", **options) == reference
    assert next(model.parameters()).is_cuda
