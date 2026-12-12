import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from embodied_ai import launch


def test_doctor_optional_dependencies(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "sim_py", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(sys, "argv", ["embodied", "doctor", "--json"])
    assert launch.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert not any(report[k] for k in ("native", "ml", "cuda"))
    sys.argv.extend(["--require", "native"])
    assert launch.main() == 1


def test_doctor_required_capabilities(monkeypatch):
    monkeypatch.setitem(sys.modules, "sim_py", SimpleNamespace(PyEncodedVecEnv=object, PyArena=object))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__="cpu", cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(sys, "argv", ["embodied", "doctor", "--require", "native", "--require", "ml"])
    assert launch.main() == 0
    sys.argv.extend(["--require", "cuda"])
    assert launch.main() == 1


@pytest.mark.parametrize("command", [*launch.COMMANDS, "benchmark", "run"])
def test_dispatch(command, monkeypatch):
    original = ["embodied", command, "--help"]
    monkeypatch.setattr(sys, "argv", original)

    def load(name, package):
        assert name == "." + launch.COMMANDS.get(command, "cli")
        assert sys.argv == ([f"embodied {command}", "--help"] if command in launch.COMMANDS else original)
        return SimpleNamespace(main=lambda: 7)

    monkeypatch.setattr(launch.importlib, "import_module", load)
    assert launch.main() == 7
    assert sys.argv is original


def test_bootstrap_refuses_unrelated_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / "bootstrap.py"
    marker = tmp_path / "keep"
    marker.touch()
    result = subprocess.run([sys.executable, script, "--venv", tmp_path], capture_output=True, text=True)
    assert result.returncode == 2
    assert "empty directory" in result.stderr
    assert list(tmp_path.iterdir()) == [marker]


def test_benchmark_arguments(monkeypatch, capsys):
    from embodied_ai import benchmark_native as bench

    monkeypatch.setattr(bench, "trial", lambda n, ticks, native: (n * ticks, (0, 0)))
    monkeypatch.setattr(sys, "argv", ["embodied throughput", "--envs", "8", "--ticks", "4", "--native-only"])
    bench.main()
    assert json.loads(capsys.readouterr().out) == {"envs": 8, "array_hz": 32}
    sys.argv.extend(["--envs", "0"])
    with pytest.raises(SystemExit, match="2"):
        bench.main()
