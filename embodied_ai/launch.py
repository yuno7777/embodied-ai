"""Lightweight entry point for local simulation and research tools."""

import argparse
import importlib
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

COMMANDS = {
    "arena": "arena",
    "imitate": "imitation",
    "recurrent": "recurrent_physics",
    "benchmark-recurrent": "benchmark_recurrent",
    "dynamics": "latent_dynamics",
    "search-replay": "search_replay",
    "survival": "survival",
    "planner-audit": "planner_audit",
    "spatial": "spatial_evaluation",
    "train": "train_native",
    "train-navigation": "train_navigation",
    "evaluate-native": "eval_native",
    "evaluate": "eval_navigation",
    "finetune": "finetune_navigation",
    "throughput": "benchmark_native",
    "tune": "tune_training",
}


def diagnostics() -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "free_disk_gib": round(shutil.disk_usage(Path.cwd()).free / 2**30, 2),
        "cargo": shutil.which("cargo"),
        "native": False,
        "ml": False,
        "cuda": False,
    }
    try:
        native = importlib.import_module("sim_py")
        for name in ("PyEncodedVecEnv", "PyArena"):
            getattr(native, name)
        report["native"] = True
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        report["native_hint"] = f"{exc}. Run python bootstrap.py --native from the checkout."
    try:
        torch = importlib.import_module("torch")
        report["torch"] = str(torch.__version__)
        report["ml"] = True
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report.update(cuda=True, gpu=props.name, vram_gib=round(props.total_memory / 2**30, 2))
        else:
            report["cuda_hint"] = "Check the driver and CUDA-enabled PyTorch build if GPU training is required."
    except (ImportError, AttributeError, OSError, RuntimeError, AssertionError) as exc:
        report["cuda_hint" if report["ml"] else "ml_hint"] = f"{exc}. Check PyTorch installation and device support."
    return report


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("Usage: embodied COMMAND [OPTIONS]\nLocal commands: doctor, " + ", ".join(COMMANDS))
        print("Also accepts all embodied-ai commands including run and benchmark. See embodied-ai --help.")
        return 0
    if args[0] == "doctor":
        parser = argparse.ArgumentParser(prog="embodied doctor", description="Inspect local capabilities without downloading anything.")
        parser.add_argument("--json", action="store_true")
        parser.add_argument("--require", action="append", default=[], choices=("native", "ml", "cuda"))
        options = parser.parse_args(args[1:])
        report = diagnostics()
        print(json.dumps(report) if options.json else "\n".join(f"{key}: {value}" for key, value in report.items()))
        return int(any(not report[name] for name in options.require))
    target = COMMANDS.get(args[0])
    original = sys.argv
    try:
        if target:
            sys.argv = [f"embodied {args[0]}", *args[1:]]
        return importlib.import_module("." + (target or "cli"), __package__).main() or 0
    finally:
        sys.argv = original


if __name__ == "__main__":
    sys.exit(main())
