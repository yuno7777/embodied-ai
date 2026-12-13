import math

import pytest

from embodied_ai.train_native import TrainConfig, _gae, train

torch = pytest.importorskip("torch")
pytest.importorskip("sim_py")


@pytest.mark.parametrize("algorithm", ["ppo", "dqn"])
@pytest.mark.parametrize("physics", [True, False])
def test_restart_is_equivalent_to_uninterrupted_training(tmp_path, algorithm, physics):
    cfg = TrainConfig(algorithm=algorithm, physics=physics, envs=4, horizon=4, batch=8, capacity=24, epochs=2, device="cpu")
    full, half, resumed = [tmp_path / name for name in ("full", "half", "resume")]
    expected = train(cfg, 128, checkpoint=full)
    train(cfg, 64, checkpoint=half, save_every=16)
    actual = train(cfg, 64, resume=half, checkpoint=resumed)
    assert math.isfinite(actual["mean_loss"])
    assert expected["optim_steps"] == actual["optim_steps"] > 0
    assert actual["env_steps"] == 128
    a, b = [torch.load(path, map_location="cpu", weights_only=True) for path in (full, resumed)]
    assert a["worlds"] == b["worlds"]
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name])
    if algorithm == "dqn":
        assert torch.equal(a["replay"]["rows"], b["replay"]["rows"])
        assert a["replay"]["ptr"] == b["replay"]["ptr"]


def test_truncations_bootstrap_but_do_not_leak_next_episode():
    rewards = torch.tensor([[1.0, 1.0], [100.0, 100.0]])
    term = torch.tensor([[True, False], [False, False]])
    timeout = torch.tensor([[False, True], [False, False]])
    adv = _gae(torch, rewards, torch.zeros_like(rewards), torch.full_like(rewards, 4.0), term, timeout, 0.5)
    assert adv[0].tolist() == [1.0, 3.0]


def test_cuda_requires_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        train(TrainConfig(device="cuda"), 32)


@pytest.mark.parametrize("algorithm", ["dqn", "ppo"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_amp_smoke(algorithm):
    summary = train(TrainConfig(algorithm=algorithm, device="cuda", amp="fp16", batch=16, envs=8, horizon=8), 128)
    assert summary["peak_vram_mib"] > 0
    assert summary["optim_steps"] > 0
    assert math.isfinite(summary["mean_loss"])


def test_wrapped_replay_and_borrowed_sample():
    import numpy as np

    from embodied_ai.native_rollouts import DIM, MASK_END, Batch
    from embodied_ai.train_native import Ring

    ring = Ring(5)
    for start in (0, 3):
        ids = np.arange(start, start + 3)
        rows = np.broadcast_to(ids[:, None], (3, MASK_END + 3)).astype(np.float32)
        ring.append(Batch.unpack(rows), ids, Batch.unpack(rows + 1))
    expected = np.array([5, 1, 2, 3, 4])
    for col in (0, -3):
        np.testing.assert_array_equal(ring.rows[:, col], expected)
    for col in (DIM, -2, 2 * DIM):
        np.testing.assert_array_equal(ring.rows[:, col], expected + 1)
    rng = np.random.default_rng(7)
    first = ring.sample(rng, 3)
    indices = np.random.default_rng(7).choice(5, 3, replace=False)
    np.testing.assert_array_equal(first, ring.rows[indices])
    assert ring.sample(rng, 3) is first
    assert ring.sample(rng, 4).shape[0] == 4


def test_ppo_reuses_values_except_at_timeouts_and_rollout_end(monkeypatch):
    import numpy as np

    from embodied_ai import train_native as trainer
    from embodied_ai.native_rollouts import MASK_END, Batch

    def frame(value, timeout=False):
        rows = np.ones((2, MASK_END + 3), dtype=np.float32)
        rows[:, 0] = value
        rows[:, -2:] = 0
        rows[0, -1] = timeout
        return Batch.unpack(rows)

    class Env:
        tick = 0

        def step_async(self, actions):
            self.tick += 1

        def step_wait(self):
            return frame(self.tick, self.tick in (1, 3))

        def reset_done(self):
            batch = self.step_wait()
            if batch.truncated[0]:
                batch.features[0, 0] = 99
            return batch

    learner = trainer.Learner(TrainConfig(algorithm="ppo", envs=2, horizon=3, epochs=1, device="cpu"))
    original = learner.forward
    widths = []

    def predict(x):
        if torch.is_grad_enabled():
            return original(x)
        widths.append(len(x))
        pred = original(x)
        pred[:, -1] = x[:, 0]
        return pred

    def check(t, rewards, values, successors, *args):
        assert successors.tolist() == [[1, 1], [2, 2], [3, 3]]
        return _gae(t, rewards, values, successors, *args)

    monkeypatch.setattr(learner, "forward", predict)
    monkeypatch.setattr(trainer, "_gae", check)
    learner.ppo_rollout(Env(), frame(0))
    assert widths == [2] * 5


def test_resume_detects_cpu_thread_change(tmp_path):
    path = tmp_path / "checkpoint.pt"
    cfg = TrainConfig(device="cpu", envs=4)
    train(cfg, 8, checkpoint=path)
    data = torch.load(path, weights_only=True)
    data["torch_threads"] += 1
    torch.save(data, path)
    with pytest.raises(ValueError, match="--threads"):
        train(cfg, 8, resume=path)
    del data["torch_threads"]
    del data["config"]["physics"]
    torch.save(data, path)
    assert train(cfg, 8, resume=path)["env_steps"] == 16


def test_tuner_rejects_runs_without_updates():
    from embodied_ai.tune_training import measure

    with pytest.raises(ValueError, match="DQN update"):
        measure(TrainConfig(batch=64), 64, 1)
    with pytest.raises(ValueError, match="rollout size"):
        measure(TrainConfig(algorithm="ppo", batch=2048), 1024, 1)


def test_tuner_reports_fastest_and_recovers_from_oom(monkeypatch, capsys):
    import json
    import sys

    from embodied_ai import tune_training as tuner

    calls = []

    def fake_train(cfg, steps):
        calls.append((cfg.batch, steps))
        if cfg.batch == 128:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return {"steps_per_sec": 1000 / cfg.batch, "device": "cuda", "peak_vram_mib": 42}

    monkeypatch.setattr(tuner, "train", fake_train)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cleared"))
    monkeypatch.setattr(sys, "argv", ["tune", "dqn", "--device", "cuda", "--batches", "128", "64", "32", "--repeats", "2"])
    tuner.main()
    report = json.loads(capsys.readouterr().out)
    assert report["fastest_batch"] == 32
    assert report["out_of_memory"] == [128]
    assert calls[1] == "cleared"
    assert calls.count((64, 8192)) == 2


@pytest.mark.parametrize("algorithm", ["dqn", "ppo"])
def test_evaluate_native_and_prevent_cross_mode_resume(tmp_path, algorithm):
    from embodied_ai.eval_native import evaluate

    path = tmp_path / "physics.pt"
    cfg = TrainConfig(algorithm=algorithm, envs=4, horizon=4, physics=True, device="cpu", batch=8)
    report = train(cfg, 64, checkpoint=path)
    assert report["feature_dim"] == 368
    with pytest.raises(ValueError, match="configuration"):
        train(TrainConfig(algorithm=algorithm, envs=4, horizon=4, device="cpu", batch=8), 64, resume=path)
    results = evaluate(path, 2)
    assert results == evaluate(path, 2)
    for policy in ("greedy", "random", "planner"):
        assert [e["seed"] for e in results[policy]["episodes"]] == [8000, 8001]
        assert sum(results[policy]["outcomes"].values()) == 2
    with pytest.raises(ValueError, match="1000"):
        evaluate(path, 1001)
