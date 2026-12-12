import numpy as np
import pytest

from embodied_ai.replay_buffer import PrioritizedReplayBuffer, _SumTree


def test_tree_non_power_of_two_priority_updates_and_no_replacement():
    rng = np.random.default_rng(80)
    tree = _SumTree(5)
    tree.set(np.arange(5), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    tree.put(3, 20.0)
    assert tree.nodes[1] == 31
    for _ in range(32):
        indices, probs = tree.sample(5, 5, rng)
        assert sorted(indices) == [0, 1, 2, 3, 4]
        np.testing.assert_allclose(probs, np.array([1.0, 2.0, 3.0, 20.0, 5.0])[indices] / 31)


def test_large_per_wrap_and_importance_weights():
    buf = PrioritizedReplayBuffer(16385, 1, 2, alpha=1, beta_start=1)
    rng = np.random.default_rng(4)
    obs = np.zeros(1)
    for i in range(buf.capacity + 2):
        buf.add(obs, 0, float(i), obs, False)
    buf.update_priorities(np.array([0, 12, 12]), np.array([1e9, 2, 9]))
    with pytest.raises(ValueError):
        buf.update_priorities(np.array([-1]), np.array([10.0]))
    batch = buf.sample(128, rng)
    assert batch.indices[0] == 0
    assert len(set(batch.indices)) == 128
    assert batch.rewards[0] == buf.capacity
    mass = buf._priorities[batch.indices]
    np.testing.assert_allclose(batch.weights, mass.min() / mass, rtol=1e-6)
