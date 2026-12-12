"""Create or reuse a project virtual environment without modifying system Python."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv", type=Path, default=ROOT / ".venv")
    for extra in ("dev", "native", "ml"):
        parser.add_argument("--" + extra, action="store_true", help=f"Install {extra} dependencies")
    args = parser.parse_args()
    if sys.version_info < (3, 12):  # noqa: UP036 - runs before package installation
        parser.error("Use Python 3.12 or newer.")
    if args.native and not shutil.which("cargo"):
        parser.error("Install a Rust toolchain with cargo on PATH before using --native.")
    env = args.venv.absolute()
    binaries = env / ("Scripts" if os.name == "nt" else "bin")
    python = binaries / ("python.exe" if os.name == "nt" else "python")
    if not (env / "pyvenv.cfg").is_file():
        if env.exists() and (not env.is_dir() or any(env.iterdir())):
            parser.error("Choose an empty directory or an existing virtual environment.")
        subprocess.run([sys.executable, "-m", "venv", env], check=True)
    if not python.is_file():
        parser.error("Virtual environment has no Python executable. Choose a new --venv.")
    pip = [python, "-m", "pip", "install"]
    extras = [key for key in ("dev", "native", "ml") if getattr(args, key)]
    subprocess.run([*pip, "-e", ".[" + ",".join(extras) + "]" if extras else "."], cwd=ROOT, check=True)
    if args.native:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [python, "-m", "maturin", "build", "--release", "--locked", "--out", tmp, "--interpreter", python],
                cwd=ROOT / "rust/crates/sim-py",
                check=True,
            )
            (wheel,) = Path(tmp).glob("*.whl")
            subprocess.run([*pip, "--force-reinstall", "--no-deps", wheel], check=True)
    checks = [flag for name in ("native", "ml") if getattr(args, name) for flag in ("--require", name)]
    subprocess.run([python, "-m", "embodied_ai.launch", "doctor", *checks], check=True)
    print(f"Ready. Commands installed in {binaries}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Setup failed: {error}")
