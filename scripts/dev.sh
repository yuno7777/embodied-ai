#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SIM_SERVER_PORT="${SIM_SERVER_PORT:-8080}"
cd "$ROOT_DIR/rust"
exec cargo run -p sim-server
