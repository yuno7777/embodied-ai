import math

import pytest

from embodied_ai.train_native import TrainConfig, _gae, train

torch = pytest.importorskip("torch")
pytest.importorskip("sim_py")


@pytest.mark.parametrize("algorithm", ["ppo", "dqn"])
def test_restart_is_equivalent_to_uninterrupted_training(tmp_path, algorithm):
    cfg = TrainConfig(algorithm=algorithm, envs=4, horizon=4, batch=8, capacity=24, epochs=2, device="cpu")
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
