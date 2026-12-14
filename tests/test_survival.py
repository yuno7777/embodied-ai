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
    def mismatched(*args, **kwargs):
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


def test_detour_compares_on_path_collection_and_resets_budget(monkeypatch):
    model = sv.rp.build()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model["policy"].bias[5] = 1
    monkeypatch.setattr(sv, "HOLDOUTS", ("wide",))
    with pytest.raises(ValueError, match="require --water"):
        sv.compare(model, detour=True)
    options = dict(count=17, offset=576, holdout=True, water=True)
    standard = sv.compare(model, lanes=2, **options)
    report = sv.compare(model, lanes=2, detour=True, **options)
    assert report["detour"]
    assert "detour_outcomes" not in standard
    assert report["detour_outcomes"]["pickup_delay"] == dict(count=2, median_ticks=2)
    assert report["detour_outcomes"]["drink_delay"] == dict(count=2, median_ticks=20)
    assert report["baseline"]["redirected"] == 0 and report["extended"]["redirected"] == 2
    for before, after in zip(standard["pairs"], report["pairs"], strict=True):
        assert before["extended"] == after["baseline"]
        row = after["extended"]
        if row["seed"] in (8576, 8592):
            assert row["detour_ticks"] == [1, 2]
            assert row["water_pickups"] == [3] and row["drinks"] == [21]
            assert row["pickups"] == []
        else:
            assert row == dict(after["baseline"], detour_ticks=[])


def test_detour_requires_public_water_and_respects_action_masks():
    memory = sv.Progress()
    x = np.zeros(sv.rp.WIDTH)
    x[10 + 147 + 24 - 7] = 1

    def observe():
        return '{"visible_cells":[{"relative_position":{"x":0,"y":-1},"entities":[{"type":"item","id":"water"}]}]}'

    def unexpected():
        pytest.fail("unexpected observation request")

    assert sv.toward_water(memory, x, 5, unexpected) == 5
    x[sv.rp.DIM] = 1
    for slot in (0, 6, 7, 8):
        assert sv.toward_water(memory, x, slot, unexpected) == slot
    assert sv.toward_water(memory, x, 5, lambda: observe().replace("water", "vault_key")) == 5
    for tick in (1, 3, 5):
        memory.decisions = tick
        assert sv.toward_water(memory, x, 5, observe) == 0
    assert sv.toward_water(memory, x, 5, unexpected) == 5
    assert memory.detours == [1, 3, 5]


def test_visible_key_priority_only_overrides_eligible_decisions():
    memory = sv.Progress()
    x = np.zeros(sv.rp.WIDTH)
    x[10 + 147 + 24 + 1] = 1

    def unexpected():
        pytest.fail("unexpected observation request")

    def item(name):
        return '{"visible_cells":[{"relative_position":{"x":1,"y":0},"entities":[{"type":"item","id":"' + name + '"}]}]}'

    assert sv.toward_key(memory, x, 5, unexpected) == 5
    x[sv.rp.DIM + 2] = 1
    assert sv.toward_key(memory, x, 5, lambda: item("water")) == 5
    for slot in (2, 6, 7, 8):
        assert sv.toward_key(memory, x, slot, unexpected) == slot
    memory.decisions = 1
    assert sv.toward_key(memory, x, 5, lambda: item("service_key")) == 2
    x[sv.rp.DIM + 7] = 1
    for tick in range(2, 13):
        memory.decisions = tick
        assert sv.toward_key(memory, x, 5, unexpected) == 7
    assert sv.toward_key(memory, x, 5, unexpected) == 5
    assert memory.key_changes == list(range(1, 13))


@pytest.mark.parametrize("water", [False, True])
def test_key_priority_keeps_the_same_budget_and_water_rule(monkeypatch, water):
    model = sv.rp.build()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model["policy"].bias[5] = 1
    monkeypatch.setattr(sv, "HOLDOUTS", ("wide",))
    result = sv.compare(model, holdout=True, count=3, offset=11, lanes=2, water=water, keys=True)
    assert result["refill"] is result["refill_tick"] is None
    pair = result["pairs"][1]
    assert pair["baseline"]["seed"] == 8012
    assert pair["baseline"]["pickups"] == []
    assert pair["extended"]["key_changes"][:3] == [1, 2, 3]
    assert pair["extended"]["first_redirect"] == dict(change="start", momentum="zero")
    assert sum(g["episodes"] for g in result["redirects"]) == result["extended"]["key_redirected"]
    assert pair["extended"]["pickups"][0] == 3
    for row in pair.values():
        if isinstance(row, dict):
            assert ("water_ticks" in row) == water
    assert result["milestones"]["first_key"]["matched"] == 0
    assert result["milestones"]["second_door"]["median_tick_delta"] is None


def test_milestone_counts_missing_outcomes_without_imputing_ticks():
    pairs = [
        dict(baseline=dict(opens=a), extended=dict(opens=b))
        for a, b in [
            ([1, 20], [1, 12]),
            ([1, 8], [1, 10]),
            ([1, 14], []),
            ([], [2, 6]),
            ([], [1, 9]),
        ]
    ]
    assert sv.milestone(pairs, "opens", 1) == dict(
        baseline_reached=3, extended_reached=4, matched=2, earlier=1, later=1, median_tick_delta=-3
    )
    for options in (dict(refill=50), dict(water=True, detour=True)):
        with pytest.raises(ValueError, match="key priority"):
            sv.compare(None, keys=True, **options)


@pytest.mark.parametrize(
    "slot,selected,change,momentum",
    [(3, 2, "reverse", "with"), (1, 3, "turn", "against"), (5, 1, "start", "zero"), (5, 7, "pickup", "na")],
)
def test_key_context_uses_proposal_and_projected_velocity(slot, selected, change, momentum):
    x = np.zeros(sv.rp.WIDTH)
    x[sv.rp.DIM - len(sv.MOTION_FEATURES) + sv.MOTION_FEATURES.index("velocity_x")] = 0.5
    assert sv.redirect_context(x, slot, selected) == dict(change=change, momentum=momentum)


def test_redirect_summary_partitions_pairs_at_first_change():
    context = dict(change="reverse", momentum="zero")
    pairs = [
        dict(baseline=dict(outcome=a), extended=dict(outcome=b, first_redirect=context, opens=opens, key_changes=[2, 5]))
        for a, b, opens in [("escaped", "dead", []), ("dead", "escaped", [3]), ("escaped", "escaped", [1])]
    ]
    pairs.append(dict(extended=dict(first_redirect=None)))
    assert sv.redirect_summary(pairs) == [
        dict(**context, before_first_open=False, episodes=1, gained=0, lost=0),
        dict(**context, before_first_open=True, episodes=2, gained=1, lost=1),
    ]


def test_detour_outcomes_match_only_shared_milestones():
    def pair(a, b, first, second):
        return dict(
            baseline=dict(opens=a, outcome=first, ticks=90),
            extended=dict(opens=b, outcome=second, ticks=89, detour_ticks=[9, 10], water_pickups=[12], drinks=[13, 22]),
        )

    pairs = [
        pair([1, 14], [1, 17], "escaped", "escaped"),
        pair([1], [1, 18], "dead", "escaped"),
        pair([1, 13], [1], "escaped", "dead"),
        dict(baseline={}, extended=dict(detour_ticks=[])),
    ]
    assert sv.detour_summary(pairs) == dict(
        redirected=3,
        pickup_delay=dict(count=3, median_ticks=3),
        drink_delay=dict(count=3, median_ticks=4),
        next_door_delta=dict(count=1, median_ticks=3, baseline_reached=2, extended_reached=2),
        escape_delta=dict(count=1, median_ticks=-1),
        gained=1,
        lost=1,
    )
    assert sv.detour_summary([])["drink_delay"] == dict(count=0, median_ticks=None)
    with pytest.raises(ValueError, match="door history"):
        sv.detour_summary([pair([1, 4], [1, 11], "dead", "dead")])


def test_key_routes_exclude_idle_ticks_and_terminal_motion():
    positions = [(0, 0), (1, 0), (1, 0), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2)]
    row = dict(ticks=8, pickups=[1, 6], opens=[5])
    assert sv.key_routes(row, positions) == [
        dict(pickup=1, opened=5, crossings=2, revisits=1, backtracks=1, elapsed=4),
        dict(pickup=6, opened=None, crossings=1, revisits=0, backtracks=0, elapsed=None),
    ]
    assert sv.key_routes(dict(ticks=8, pickups=[8], opens=[]), positions)[0]["crossings"] == 0
    with pytest.raises(ValueError, match="positions"):
        sv.key_routes(row, positions[:-1])


def test_route_summary_omits_unmatched_door_times():
    def arm(opens, path):
        return dict(key_routes=sv.key_routes(dict(ticks=4, opens=opens, pickups=[1]), path))

    straight = arm([4], [(0, 0), (0, 0), (0, 0), (1, 0)])
    reverse = arm([4], [(0, 0), (0, 0), (1, 0), (0, 0)])
    missed = arm([], [(0, 0)] * 4)
    pairs = [dict(baseline=reverse, extended=straight), dict(baseline=missed, extended=reverse)]
    result = sv.route_summary(pairs)[0]
    assert result["matched"] == result["baseline_completed"] == 1
    assert result["extended_completed"] == 2
    for key in ("crossings", "revisits", "backtracks"):
        assert result["delta"][key] == dict(lower=1, higher=0, median=-1)
    assert sv.route_summary(pairs[1:])[0]["delta"]["elapsed"]["median"] is None
    assert sv.route_summary([]) == []


def test_route_audit_is_passive_across_lane_refills(monkeypatch):
    model = sv.rp.build()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model["policy"].bias[5] = 1
    monkeypatch.setattr(sv, "HOLDOUTS", ("wide",))
    args = dict(holdout=True, count=3, offset=11, water=True, keys=True)
    original = sv.compare(model, lanes=2, **args)
    audit = sv.compare(model, lanes=2, audit_routes=True, **args)
    assert audit == dict(sv.compare(model, lanes=1, audit_routes=True, **args), lanes=2)
    assert audit.pop("routes")
    for pair in audit["pairs"]:
        for name in ("baseline", "extended"):
            row = pair[name]
            assert [r["pickup"] for r in row.pop("key_routes")] == row["pickups"]
    assert audit == original


def test_exit_visibility_requires_public_item_id():
    x = np.zeros(sv.rp.WIDTH)
    assert sv.exit_distance(x, lambda: pytest.fail("empty grid")) is None
    x[10 + 3 * 49 + 24] = 1
    observation = '{"visible_cells":[{"relative_position":{"x":0,"y":0},"entities":[{"type":"item","id":"exit_key"}]}]}'
    assert sv.exit_distance(x, lambda: observation) == 0
    assert sv.exit_distance(x, lambda: observation.replace("exit_key", "service_key")) is None
    assert sv.exit_distance(x, lambda: observation.replace('"x":0', '"x":-2')) == 2


def test_exit_summary_distinguishes_unseen_missed_and_collected():
    rows = [dict(exit_seen=t, ticks=20, pickups=[]) for t in (None, 10, 11)]
    rows.append(dict(seed=3, exit_seen=12, ticks=20, pickups=[3, 7, 15]))
    assert sv.exit_summary(rows) == dict(
        episodes=4, seen=3, unseen=1, picked=1, seen_without_pickup=2, missed_with_ten_ticks=1, median_pickup_delay=3
    )
    assert sv.exit_summary(rows[:-1])["median_pickup_delay"] is None
    for tick in (None, 16):
        with pytest.raises(ValueError, match="before visibility"):
            sv.exit_summary([dict(rows[-1], exit_seen=tick)])
    with pytest.raises(ValueError, match="holdout"):
        sv.compare(None, audit_exit=True)
    with pytest.raises(ValueError, match="holdout"):
        sv.run_arm(None, "service", 1, 0, 1, 0, audit_exit=True)


def test_exit_visibility_resets_and_preserves_paired_outcomes(monkeypatch):
    torch.manual_seed(35)
    actor = sv.rp.build()
    monkeypatch.setattr(sv, "HOLDOUTS", ("wide",))
    settings = dict(count=4, offset=320, holdout=True, keys=True, water=True)
    original = sv.compare(actor, lanes=2, **settings)
    audit = sv.compare(actor, lanes=2, audit_exit=True, **settings)
    assert audit == dict(sv.compare(actor, lanes=1, audit_exit=True, **settings), lanes=2)
    assert audit.pop("exit_visibility")["baseline"]["episodes"] == 4
    for p in audit["pairs"]:
        for arm in ("baseline", "extended"):
            p[arm].pop("exit_distance")
            p[arm].pop("exit_seen")
    assert audit == original
