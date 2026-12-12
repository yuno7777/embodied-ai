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
def test_trace_recovery_and_ordered_resets(workers):
    with NativeRollouts(4, workers=workers) as vec:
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
        assert initial.features.shape == (4, 353)
