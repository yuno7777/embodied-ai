import json

import pytest

from embodied_ai.arena import frame, match
from embodied_ai.train_navigation import challenge

sim_py = pytest.importorskip("sim_py")


@pytest.mark.parametrize(("level", "mode"), [("cycling", "team"), ("default", "race")])
def test_motion_replay_from_commands_and_public_sensors(level, mode):
    run = match(43, level, mode, physics=True)
    arena = sim_py.PyArena(run["seed"], json.dumps(run["config"]), mode == "team", physics=True)
    assert run["physics_version"] == 1
    assert json.loads(arena.terrain()) == run["terrain"]
    tiles = run["terrain"]["tiles"]
    assert len(tiles) == run["height"] and all(len(row) == run["width"] for row in tiles)
    assert {tile for row in tiles for tile in row} == {"stone", "ice", "mud"}
    conditions = set()
    for actions, expected in zip(run["commands"], run["frames"][1:], strict=True):
        arena.step(json.dumps(actions))
        public = json.loads(arena.observe())
        states = json.loads(arena.snapshot())["states"]
        for obs, state, saved in zip(public, states, expected, strict=True):
            assert frame(state, saved["action"]) == saved
            sensors = obs["motion"]
            assert sensors == saved["motion"]
            assert "tiles" not in obs and "tiles" not in sensors
            x, y = saved["pos"]
            assert tiles[y][x] == sensors["surface"]
            assert max(map(abs, sensors["offset"])) <= run["terrain"]["unit"] // 2
            conditions.add((sensors["night"], sensors["rain"]))
    assert {night for night, _ in conditions} == {True, False}
    assert {rain for _, rain in conditions} == {True, False}
    assert all(f["result"] for f in run["frames"][-1])
    if mode == "team":
        assert run["outcome"] == "Team escaped"
    else:
        assert {f["result"] for f in run["frames"][-1]} == {"dead", "escaped"}


def test_motion_is_optional_and_pair_validation_is_atomic(tmp_path):
    args = (43, json.dumps(challenge("cycling")), True)
    grid = sim_py.PyArena(*args)
    assert all("motion" not in obs for obs in json.loads(grid.observe()))
    with pytest.raises(ValueError, match="physics"):
        grid.terrain()
    game = sim_py.PyArena(*args, physics=True)
    before = game.snapshot()
    with pytest.raises(ValueError):
        game.step('[{"type":"move","direction":"east"},null]')
    assert game.snapshot() == before
    match(43, "cycling", "team", tmp_path)
    cold = match(43, "cycling", "team", tmp_path, physics=True)
    assert cold["remembered"] == [0, 0]
    assert min(match(43, "cycling", "team", tmp_path, physics=True)["remembered"]) > 0
