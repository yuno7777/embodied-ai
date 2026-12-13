import numpy as np
import pytest

from embodied_ai.fast_env import FastVecEnv
from embodied_ai.native_rollouts import NativeRollouts
from embodied_ai.observation_encoder import ObservationEncoder, discrete_action_mask, resolve_discrete_action

pytest.importorskip("sim_py")


@pytest.mark.parametrize("mode", ["normal", "minimal", "rich", "noisy", "delayed", "oracle", "directional_fov"])
def test_matches_public_observations_and_actions(mode):
    enc = ObservationEncoder()
    rng = np.random.default_rng(42)
    with NativeRollouts(8, mode) as vec, FastVecEnv(8, observation_mode=mode, auto_reset=False) as ref:
        obs, _ = ref.reset_all()
        batch = vec.reset([(i, []) for i in range(8)])
        for _ in range(40):
            np.testing.assert_array_equal(batch.features, np.stack([enc.encode(o) for o in obs]))
            np.testing.assert_array_equal(batch.masks, np.stack([discrete_action_mask(o) for o in obs]))
            slots = np.array([rng.choice(np.flatnonzero(m)) for m in batch.masks])
            vec.step_async(slots)
            obs, rewards, term, trunc, _ = ref.step_all([resolve_discrete_action(o, i) for o, i in zip(obs, slots, strict=True)])
            batch = vec.step_wait()
            np.testing.assert_array_equal(batch.rewards, rewards)
            np.testing.assert_array_equal(batch.terminated, term)
            np.testing.assert_array_equal(batch.truncated, trunc)
            if (term | trunc).any():
                break


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("physics", [False, True])
def test_trace_recovery_and_ordered_resets(workers, physics):
    with NativeRollouts(4, workers=workers, physics=physics) as vec:
        initial = vec.reset([(i, []) for i in range(4)])
        with pytest.raises(ValueError):
            vec.step_async(np.array([5, 5, 5, 9]))
        assert vec.state() == [(i, []) for i in range(4)]
        slots = np.full(4, 5)
        vec.step_async(slots)
        slots.fill(8)
        with pytest.raises(RuntimeError):
            vec.state()
        batch = vec.step_wait()
        saved = vec.state()
        assert saved == [(i, [5]) for i in range(4)]
        np.testing.assert_array_equal(vec.reset(saved).features, batch.features)
        for _ in range(300):
            vec.step_async(np.full(4, 5))
            final = vec.step_wait()
            if (final.terminated | final.truncated).any():
                terminal = final.features.copy()
                new = vec.reset_done()
                np.testing.assert_array_equal(terminal, final.features)
                assert not np.any(new.terminated | new.truncated)
                for i in np.flatnonzero(final.terminated | final.truncated):
                    assert vec.state()[i] == (i + 4, [])
                break
        else:
            pytest.fail("wait policy should terminate or truncate")
        assert initial.features.shape == (4, 368 if physics else 353)


def test_physics_features_match_arena_sensors_across_weather_and_light():
    import json

    from sim_py import PyArena

    from embodied_ai.native_rollouts import DIM, MOTION_FEATURES

    cfg = dict(generator_version=1, min_width=11, max_width=17, min_height=7, max_height=11, max_attempts=16)
    arena = PyArena(43, json.dumps(cfg), False, physics=True)
    enc = ObservationEncoder()
    rng = np.random.default_rng(17)
    with NativeRollouts(1, physics=True) as vec:
        batch = vec.reset([(43, [])])
        for tick in range(80):
            obs = json.loads(arena.observe())[0]
            m = obs.pop("motion")
            extra = [
                *(v / 1024 for v in m["offset"] + m["velocity"]),
                *(m["surface"] == ground for ground in ["stone", "mud", "ice"]),
                m["contact"],
                *(m["crossed"] == d for d in ["north", "south", "east", "west"]),
                m["rain"],
                m["night"],
                m["vision"] / 2,
            ]
            assert len(extra) == len(MOTION_FEATURES)
            np.testing.assert_array_equal(batch.features[0, :DIM], enc.encode(obs))
            np.testing.assert_array_equal(batch.features[0, DIM:], extra)
            np.testing.assert_array_equal(batch.masks[0], discrete_action_mask(obs))
            if tick in (39, 45, 64):
                restored = vec.reset(vec.state())
                np.testing.assert_array_equal(restored.features, batch.features)
            slot = rng.choice(np.flatnonzero(batch.masks[0, :6]))
            req = resolve_discrete_action(obs, int(slot)).model_dump(exclude_none=True)
            reward = json.loads(arena.step(json.dumps([req, {"type": "wait"}])))[0]
            vec.step_async(np.array([slot]))
            batch = vec.step_wait()
            assert batch.rewards[0] == reward


def test_physics_requires_normal_mode():
    with pytest.raises(ValueError, match="normal"):
        NativeRollouts(1, mode="delayed", physics=True)


def test_stepping_benchmark_preserves_paired_samples():
    from embodied_ai.benchmark_stepping import measure

    report = measure(8, 4, 2)
    assert report["movement_actions"] == 0
    assert measure(8, 16, 2, movement=True)["movement_actions"] > 0
    assert len(report["parallel_ns"]) == len(report["serial_ns"]) == 2
    ratios = [s / p for s, p in zip(report["serial_ns"], report["parallel_ns"], strict=True)]
    assert report["median_speedup"] == pytest.approx(sum(ratios) / 2)
    assert report["parallel_wins"] == sum(r > 1 for r in ratios)
    for args in [(0, 5, 2), (513, 5, 2), (8, 101, 2), (8, 0, 2), (8, 4, 1)]:
        with pytest.raises(ValueError):
            measure(*args)
