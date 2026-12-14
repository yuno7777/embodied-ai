import json

import numpy as np
import pytest

from embodied_ai import recurrent_physics as rp
from embodied_ai.navigation import NavigationMap

torch = pytest.importorskip("torch")
pytest.importorskip("sim_py")


def test_case_cannot_steal_an_unlock_command():
    # This vault layout places an open supply case beside the service gate.
    env = rp.environment("vault")
    grid = rp.environment("vault", key_actions=False)
    teacher = NavigationMap()
    trace = []
    env.reset([0], [(3, [])])
    for _ in range(50):
        obs = json.loads(env.public_observation(0))
        teacher.observe(obs)
        action = teacher.plan(obs)
        trace.append(action)
        row = env.step(np.array([action], dtype=np.int64))
        if action == 6:
            break
    assert trace[-1] == 6
    restored = env.reset([0], [(3, trace)])
    np.testing.assert_array_equal(restored[:, :-3], row[:, :-3])
    grid.reset([0], [(3, trace)])

    def door_state(world):
        observation = json.loads(world.public_observation(0))
        return next(e["state"] for c in observation["visible_cells"] for e in c["entities"] if e["id"] == "service_door")

    assert door_state(env) == "open"
    assert door_state(grid) == "locked"


def test_learner_trajectory_records_executed_actions_and_expert_labels():
    learner = rp.build()
    with torch.no_grad():
        for p in learner.parameters():
            p.zero_()
        learner["policy"].bias[5] = 1
    data = rp.episode(rp.environment("default"), 3, learner)
    assert data.shape[1] == rp.WIDTH + 1
    assert not data[0, rp.DIM + rp.ACTIONS : -1].any()
    assert np.all(data[1:, rp.DIM + rp.ACTIONS + 5] == 1)
    assert np.any(data[:, -1] != 5)
    assert np.all(data[np.arange(len(data)), rp.DIM + data[:, -1].astype(int)] == 1)


def test_recurrent_checkpoint_evaluates_with_no_map_or_teacher(tmp_path, monkeypatch):
    path = tmp_path / "recurrent.pt"
    info = rp.train(path, worlds=1, epochs=1, dagger_worlds=1, dagger_epochs=1)
    assert np.isfinite(info["loss"] + info["dagger_loss"]).all()
    model = rp.load(path)

    def forbidden(*args, **kwargs):
        pytest.fail("planner or map accessed at inference")

    monkeypatch.setattr(NavigationMap, "observe", forbidden)
    monkeypatch.setattr(NavigationMap, "plan", forbidden)
    for level in rp.LEVELS:
        r = rp.evaluate(model, level, 1)
        assert r["episodes"][0]["seed"] == 8000
        assert sum(r["actions"].values()) == r["episodes"][0]["ticks"]
    assert rp.evaluate(model, "cycling", 1) == r
    ablated = rp.evaluate(model, "vault", 1, "test", reset_memory=True)
    assert ablated["episodes"][0]["seed"] == 9000


def test_training_and_eval_ranges_do_not_overlap(tmp_path):
    with pytest.raises(ValueError, match="training"):
        rp.train(tmp_path / "bad.pt", start=7999, worlds=1, dagger_worlds=1)
    with pytest.raises(ValueError, match="training"):
        rp.collect(1, 8000)
    with pytest.raises(ValueError, match="1000"):
        rp.evaluate(None, "default", 1001)
    with pytest.raises(ValueError, match="level"):
        rp.environment("unknown")


@pytest.mark.parametrize("reset_memory", [True, False])
def test_batched_actions_match_scalar_after_refill_and_drain(reset_memory):
    torch.manual_seed(7)
    model = rp.build()
    reference = rp.evaluate(model, "vault", 7, trace=True, reset_memory=reset_memory)
    for lanes in (3, 12):
        assert rp.evaluate(model, "vault", 7, lanes=lanes, trace=True, reset_memory=reset_memory) == reference


def test_benchmark_checks_parity_and_auto_fallback(tmp_path, monkeypatch):
    from embodied_ai import benchmark_recurrent as bench

    path = tmp_path / "actor.pt"
    torch.save(dict(format=rp.FORMAT, model=rp.build().state_dict()), path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rp, "LEVELS", ("default",))
    result = bench.benchmark(path, 2, 2, 1, "auto")
    assert result["ticks"] > 0 and result["speedup"] > 0 and result["device"] == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        rp.evaluate(None, "default", 2, device="cuda")
    with pytest.raises(ValueError, match="lanes"):
        rp.evaluate(None, "default", 2, lanes=0)
    with pytest.raises(ValueError, match="repeat"):
        bench.benchmark(path, 2, 2, 0, "cpu")
    monkeypatch.setattr(rp, "evaluate", lambda *args, **kwargs: dict(flag=kwargs["lanes"]))
    with pytest.raises(ValueError, match="differ"):
        bench.benchmark(path, 2, 2, 1, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_inference_keeps_deterministic_wait_traces():
    model = rp.build()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model["policy"].bias[5] = 1
    expected = rp.evaluate(model, "default", 3, trace=True)
    assert rp.evaluate(model, "default", 3, lanes=2, device="cuda", trace=True) == expected


def test_native_batch_compaction_preserves_survivor_and_rejects_empty():
    env = rp.environment("cycling", lanes=2)
    with pytest.raises(ValueError, match="live lane"):
        env.discard_finished()
    env.reset([0, 1], [(8000, []), (8001, [])])
    wait = np.array([5, 5], dtype=np.int64)
    while True:
        rows = env.step(wait, parallel=False)
        if rows[:, -2:].any():
            break
    done = np.flatnonzero(rows[:, -2:].any(axis=1)).tolist()
    # Always leave one lane live, even if both terminated together.
    if done == [1]:
        survivor = 0
    else:
        survivor = 1
    env.reset([survivor], [(8011, [])])
    before = env.public_observation(survivor)
    env.discard_finished()
    assert env.public_observation(0) == before
    assert env.step(wait[:1]).shape[0] == 1
    with pytest.raises(ValueError):
        env.reset([1], [(8000, [])])


def test_stage_profile_separates_search_and_inference(tmp_path, monkeypatch):
    from embodied_ai import benchmark_recurrent as bench
    from embodied_ai import latent_dynamics as ld

    path = tmp_path / "actor.pt"
    world = tmp_path / "world.pt"
    torch.save(dict(format=rp.FORMAT, model=rp.build().state_dict()), path)
    torch.save(dict(format=ld.FORMAT, actor_sha256=ld.digest(path), model=ld.build().state_dict()), world)
    monkeypatch.setattr(rp, "LEVELS", ("default",))
    profile = bench.profile(path, 2, 2, "cpu", world)
    for mode in ("batched", "adaptive_cpu"):
        row = profile[mode]
        assert row["ticks"] > 0
        assert row["stage_seconds"]["simulation"] > 0
        assert row["stage_seconds"]["inference"] > 0
        assert row["other_seconds"] >= 0
        assert sum(row["stage_seconds"].values()) + row["other_seconds"] == pytest.approx(row["total_seconds"])
    assert "planning" not in profile["batched"]["stage_seconds"]
    assert profile["adaptive_cpu"]["stage_seconds"]["planning"] >= 0


def test_curriculum_reorders_without_dropping_or_resampling():
    torch.manual_seed(12)
    uniform = rp.epoch_order(20, False)
    expected_next = torch.randperm(20)
    torch.manual_seed(12)
    staged = rp.epoch_order(20, True)
    assert torch.equal(rp.epoch_order(20, False), expected_next)
    assert torch.equal(staged.sort().values, torch.arange(20))
    assert torch.equal(staged % 4, torch.arange(4).repeat_interleave(5))
    for layout in range(4):
        assert torch.equal(staged[staged % 4 == layout], uniform[uniform % 4 == layout])
    with pytest.raises(ValueError, match="complete sets"):
        rp.epoch_order(5, True)


def test_curriculum_checkpoint_and_paired_comparison(tmp_path, monkeypatch):
    path = tmp_path / "staged.pt"
    with pytest.raises(ValueError, match="curriculum"):
        rp.train(path, epochs=1, curriculum_epochs=2)
    info = rp.train(path, worlds=2, epochs=2, batch=2, curriculum_epochs=1)
    assert info["curriculum_epochs"] == 1
    assert len(info["loss"]) == 2
    monkeypatch.setattr(rp, "HOLDOUTS", ("wide",))
    result = rp.compare(path, path, count=2, offset=998, holdout=True, lanes=2)
    assert result["baseline_sha256"] == result["candidate_sha256"]
    assert list(result["levels"]) == ["wide"]
    assert [row["baseline"]["seed"] for row in result["pairs"]] == [8998, 8999]
    assert result["summary"]["delta_ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="1000"):
        rp.compare(path, path, count=2, offset=999)


def test_public_planner_audit_matches_demonstration_labels():
    from embodied_ai import planner_audit as audit

    env = rp.environment("vault")
    demonstration = rp.episode(env, 7)
    row = audit.rollout(env, 7)
    np.testing.assert_array_equal(row["trace"], demonstration[:, -1])
    assert row["ticks"] == len(demonstration)
    assert row["pickups"] == [tick for kind, tick in env.survival_events(0) if kind == "ItemPickedUp"]
    assert row["opens"] == [tick for kind, tick in env.survival_events(0) if kind == "DoorOpened"]


def test_planner_audit_partitions_and_pairing():
    from embodied_ai import planner_audit as audit

    for bad in (
        dict(training=True, holdout=True),
        dict(training=True, actor=object()),
        dict(count=0),
        dict(offset=-1),
        dict(offset=999, count=2),
        dict(training=True, offset=8000, count=1),
    ):
        with pytest.raises(ValueError):
            audit.audit(**bad)
    training = audit.audit(count=1, offset=7999, training=True)
    assert tuple(training["levels"]) == rp.LEVELS and training["paired"] is None
    for part in training["levels"].values():
        assert part["episodes"][0]["seed"] == 7999
        assert "trace" not in part["episodes"][0]
    report = audit.audit(count=2, offset=998, holdout=True, actor=rp.build())
    assert tuple(report["levels"]) == rp.HOLDOUTS
    assert report["paired"]["episodes"] == 4
    for part in report["levels"].values():
        assert [p["planner"]["seed"] for p in part["episodes"]] == [8998, 8999]
        for name in ("planner", "policy"):
            assert sum(part[name]["outcomes"].values()) == 2
            assert part[name]["steps"] == sum(p[name]["ticks"] for p in part["episodes"])


def test_planner_audit_failure_stages_count_only_failed_trajectories():
    from embodied_ai.planner_audit import summarize

    rows = [
        dict(outcome="escaped", ticks=110, pickups=[2, 20, 79], opens=[10, 45, 108]),
        dict(outcome="dead", ticks=149, pickups=[1, 20], opens=[10], dehydration_ticks=50),
        dict(outcome="timeout", ticks=200, pickups=[], opens=[], dehydration_ticks=0),
    ]
    summary = summarize(rows)
    assert summary["failed_steps"] == 349
    assert summary["failures_with_dehydration"] == 1
    assert summary["failure_stage"] == {"2 pickups, 1 doors": 1, "0 pickups, 0 doors": 1}
    assert summary["second_open"] == dict(count=1, median_tick=45)
    assert summary["third_pickup_after_second"] == dict(count=1, median_ticks=34)
    assert summary["escape_after_third"] == dict(count=1, median_ticks=31)
    assert summarize(rows[1:])["escape_after_third"] == dict(count=0, median_ticks=None)


def test_survival_benchmark_compares_held_out_actions(tmp_path, monkeypatch):
    from embodied_ai import benchmark_recurrent as bench

    actor = rp.build()
    with torch.no_grad():
        for param in actor.parameters():
            param.zero_()
        actor["policy"].bias[5] = 1
    path = tmp_path / "actor.pt"
    torch.save(dict(format=rp.FORMAT, model=actor.state_dict()), path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(rp, "HOLDOUTS", ("wide",))
    report = bench.benchmark(path, 3, 2, 1, "auto", survival="keys-water")
    assert report["levels"] == ["wide"] and report["worlds"] == 3
    assert report["survival"] == "keys-water" and report["device"] == "cpu"
    assert report["ticks"] > 0 and report["speedup"] > 0
    with pytest.raises(ValueError, match="survival mode"):
        bench.benchmark(path, 3, 2, 1, "auto", survival="unknown")


@pytest.mark.parametrize("changed_call", [2, 4])
def test_survival_benchmark_rejects_trace_only_regressions(monkeypatch, changed_call):
    from embodied_ai import benchmark_recurrent as bench
    from embodied_ai import survival

    monkeypatch.setattr(rp, "HOLDOUTS", ("wide",))
    monkeypatch.setattr(rp, "load", lambda _: None)
    calls = []

    def changed(*args, **kwargs):
        calls.append(kwargs)
        return [dict(ticks=1, outcome="dead", trace=[int(len(calls) == changed_call)])]

    monkeypatch.setattr(survival, "run_arm", changed)
    with pytest.raises(ValueError, match=r"differ|changed"):
        bench.benchmark(None, 2, 2, 1, "cpu", survival="detour")
    assert all(c["water"] and c["detour"] and not c["keys"] for c in calls)


def test_search_benchmark_checks_actions_at_equal_lane_counts(tmp_path, monkeypatch):
    from embodied_ai import benchmark_recurrent as bench
    from embodied_ai import latent_dynamics as ld

    path = tmp_path / "actor.pt"
    world = tmp_path / "model.pt"
    torch.save(dict(format=rp.FORMAT, model=rp.build().state_dict()), path)
    torch.save(dict(format=ld.FORMAT, actor_sha256=ld.digest(path), model=ld.build().state_dict()), world)
    monkeypatch.setattr(rp, "LEVELS", ("cycling",))
    calls = []

    def fake(*args, trace, group_search, device):
        assert trace and args[6] == 2 and device == "cpu"
        calls.append(group_search)
        return [dict(outcome="escaped", ticks=1, trace=[int(group_search and len(calls) > 6)], searches=1)] * 2

    monkeypatch.setattr(ld, "batch_rollout", fake)
    result = bench.benchmark(path, 2, 2, 2, "cpu", search_model=world)
    assert calls == [False, True, False, True, True, False]
    assert result["search"]["searches"] == 2
    assert set(result["seconds"]) == {"per_lane", "grouped"}
    with pytest.raises(ValueError, match="differs"):
        bench.benchmark(path, 2, 2, 1, "cpu", search_model=world)
    with pytest.raises(ValueError, match="search or survival"):
        bench.benchmark(path, 2, 2, 1, "cpu", search_model=world, survival="water")
