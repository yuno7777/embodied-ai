"""Numerical and ownership contracts for the optimized training and rollout paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from embodied_ai import cli
from embodied_ai.datasets import StreamingTrajectoryWriter, export_jsonl
from embodied_ai.dqn import DuelingDQNConfig, DuelingDQNPolicy
from embodied_ai.observation_encoder import ObservationEncoder, ObservationEncoderConfig, discrete_action_mask, resolve_discrete_action
from embodied_ai.replay_buffer import PrioritizedReplayBuffer, ReplayBuffer
from embodied_ai.world_model import EnsembleWorldModel, LinearWorldModel, MPCWorldModelPlanner


@pytest.mark.parametrize("n", [5, 40])
def test_fit_matches_full_ridge_solve(n):
    rng = np.random.default_rng(4)
    x, y = rng.random((2, n, 12), dtype=np.float32)
    actions = rng.integers(0, 3, n)
    rewards = rng.standard_normal((n, 1))
    model = LinearWorldModel(12, 3)
    stats = model.fit(x, actions, y, rewards)
    design = np.column_stack((x, np.eye(3)[actions], np.ones(n)))
    targets = np.column_stack((y.astype(float) - x, rewards))
    expected = np.linalg.solve(design.T @ design + model.l2_reg * np.eye(16), design.T @ targets)
    np.testing.assert_allclose(np.column_stack((model.w_obs, model.w_rew)), expected, atol=1e-6)
    _, predicted = model.predict(x, actions)
    assert stats["reward_mse"] == pytest.approx(np.mean((predicted - rewards[:, 0]) ** 2), abs=1e-6)


@pytest.mark.parametrize("horizon", [1, 4])
@pytest.mark.parametrize("ensemble", [True, False])
def test_batched_planner_matches_seeded_action_by_action_reference(horizon, ensemble):
    encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=1))
    dim = encoder.feature_dim
    world = EnsembleWorldModel(dim, num_models=2) if ensemble else LinearWorldModel(dim)
    rng = np.random.default_rng(91)
    for model in world.models if ensemble else [world]:
        model.w_obs[:] = rng.normal(0, 0.02, model.w_obs.shape)
        model.w_rew[:] = rng.normal(0, 0.05, model.w_rew.shape)
    obs = {"allowed_action_types": ["move", "inspect", "wait"], "agent": {"energy": 95}}
    planner = MPCWorldModelPlanner(world, encoder=encoder, horizon=horizon, num_rollouts=5, seed=12, uncertainty_coef=-0.2)
    ref_rng = np.random.default_rng(12)
    valid = np.flatnonzero(discrete_action_mask(obs))
    values = []
    for first in valid:
        states = np.repeat(encoder.encode(obs)[None, :], 5, axis=0)
        returns = np.zeros(5)
        for t in range(horizon):
            acts = ref_rng.choice(valid, size=5) if t else np.full(5, first)
            states, rewards = planner._step_model(states, acts)
            returns += planner.discount**t * rewards
        values.append(float(returns.mean()))
    decision = planner.decide(obs)
    assert decision.action == resolve_discrete_action(obs, valid[np.argmax(values)])
    assert decision.agent_metadata.value_estimate == pytest.approx(max(values), abs=0.0001)
    assert decision.agent_metadata.planner.expanded_nodes == len(valid) * 5 * horizon
    assert planner.rng.bit_generator.state == ref_rng.bit_generator.state


@pytest.mark.parametrize("buffer_type", [ReplayBuffer, PrioritizedReplayBuffer])
def test_sample_arrays_do_not_alias_storage(buffer_type):
    buffer = buffer_type(1, 3, 2)
    buffer.add(np.ones(3), 1, 3, np.ones(3), True)
    rng = np.random.default_rng(3)
    sample = buffer.sample(1, rng)
    for array in vars(sample).values():
        array.fill(0)
    unchanged = buffer.sample(1, rng)
    for key in ("observations", "actions", "rewards", "next_observations", "terminated", "next_action_masks"):
        assert getattr(unchanged, key).all()


def test_encoder_results_are_caller_owned_and_clipped():
    encoder = ObservationEncoder(ObservationEncoderConfig(clip_value=0.8))
    obs = {"agent": {"energy": 110, "health": -3}, "visible_cells": [{"relative_position": {"x": 0, "y": 0}, "terrain": "wall"}]}
    vec = encoder.encode(obs)
    encoder.encode({})
    expected = np.concatenate([encoder.encode_scalars(obs), encoder.encode_grid(obs).ravel()])
    np.testing.assert_array_equal(vec, np.clip(expected, -0.8, 0.8))


def test_export_preserves_previous_file_on_late_error_and_streaming_keeps_no_rows(tmp_path):
    path = tmp_path / "test.jsonl"
    export_jsonl([{"step": 1}], path)
    with pytest.raises(ValueError):
        export_jsonl([{"step": 2}, {"trajectory_schema_version": 1}], path)
    assert json.loads(path.read_text()) == {"step": 1}
    assert list(tmp_path.iterdir()) == [path]
    with StreamingTrajectoryWriter(tmp_path, stem="test", write_parquet_shards=False) as writer:
        writer.write({"step": 2})
        assert not writer._buffer
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == [1, 2]


def test_evaluation_loads_checkpoint_once(monkeypatch, tmp_path):
    policy = DuelingDQNPolicy(DuelingDQNConfig(obs_dim=73, hidden_dim=8))
    checkpoint = policy.save(tmp_path / "agent.json")
    reads = []
    original = Path.read_text

    def count_read(path, **kwargs):
        reads.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", count_read)
    loaded, encoder = cli._evaluation_policy(argparse.Namespace(checkpoint=checkpoint, grid_radius=1))
    assert reads == [checkpoint]
    assert encoder.feature_dim == loaded.config.obs_dim
    np.testing.assert_array_equal(loaded.params["w1"], policy.params["w1"])
