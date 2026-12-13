import numpy as np
import pytest

from embodied_ai.imitation import DIM, collect, evaluate_clone, load_clone, train_clone
from embodied_ai.navigation import NavigationMap
from embodied_ai.train_native import TrainConfig, train

torch = pytest.importorskip("torch")
pytest.importorskip("sim_py")


@pytest.mark.parametrize(("start", "count"), [(-1, 2), (7999, 2), (8000, 1), (0, 0)])
def test_only_training_worlds_can_be_cloned(start, count):
    with pytest.raises(ValueError, match="training"):
        collect(start, count)


def test_demonstrations_are_reproducible_and_legal():
    data = collect(1, 2)
    np.testing.assert_array_equal(data, collect(1, 2))
    assert np.isfinite(data).all()
    assert np.all(data[np.arange(len(data)), DIM + data[:, -1].astype(int)] == 1)


@pytest.mark.parametrize("kind", ["trail", "dqn", "ppo"])
def test_clone_inference_never_invokes_teacher(tmp_path, monkeypatch, kind):
    path = tmp_path / "policy.pt"
    info = train_clone(path, kind, worlds=2, epochs=2, batch=32)
    assert info["transitions"] > 0 and np.isfinite(info["loss"]).all()
    model, saved = load_clone(path)
    assert saved["kind"] == kind

    def forbidden(*args, **kwargs):
        pytest.fail("planner called during evaluation")

    monkeypatch.setattr(NavigationMap, "plan", forbidden)
    report = evaluate_clone(model, kind, 2)
    assert report == evaluate_clone(model, kind, 2)
    assert [e["seed"] for e in report["episodes"]] == [8000, 8001]
    assert sum(e["ticks"] for e in report["episodes"]) == sum(report["actions"].values())
    assert evaluate_clone(model, kind, 1, "test")["episodes"][0]["seed"] == 9000
    with pytest.raises(ValueError, match="1000"):
        evaluate_clone(model, kind, 1001)


def test_fresh_training_copies_model_and_target_and_rejects_incompatible_clones(tmp_path):
    init = tmp_path / "dqn.pt"
    train_clone(init, "dqn", worlds=2, epochs=1)
    model, _ = load_clone(init)
    cfg = TrainConfig(physics=True, device="cpu", envs=4, capacity=32)
    first = tmp_path / "before-update.pt"
    report = train(cfg, 4, init_clone=init, checkpoint=first)
    assert report["optim_steps"] == 0
    data = torch.load(first, weights_only=True)
    for name, weight in model.state_dict().items():
        assert torch.equal(weight, data["model"][name])
        assert torch.equal(weight, data["target"][name])
    assert train(cfg, 64, resume=first)["optim_steps"] > 0
    with pytest.raises(ValueError, match="physics"):
        train(TrainConfig(), 32, init_clone=init)
    with pytest.raises(ValueError, match="resume"):
        train(cfg, 4, init_clone=init, resume=first)
    with pytest.raises(ValueError, match="kind"):
        train(TrainConfig(algorithm="ppo", physics=True), 1024, init_clone=init)


def test_ppo_can_update_a_cloned_policy(tmp_path):
    path = tmp_path / "ppo.pt"
    train_clone(path, "ppo", worlds=2, epochs=1)
    cfg = TrainConfig(algorithm="ppo", physics=True, envs=4, horizon=4, device="cpu")
    assert train(cfg, 16, init_clone=path)["optim_steps"] > 0


def test_cli_warm_start(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from embodied_ai.train_native import main

    path = tmp_path / "clone.pt"
    train_clone(path, "dqn", worlds=1, epochs=1)
    monkeypatch.setattr(sys, "argv", ["embodied train", "dqn", "--physics", "--device", "cpu", "--steps", "128", "--init-clone", str(path)])
    main()
    assert json.loads(capsys.readouterr().out)["optim_steps"] > 0
