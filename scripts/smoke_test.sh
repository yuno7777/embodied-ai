#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8096}"
OUT_DIR="${2:-data/smoke-ci}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT_DIR/rust"
cargo build --locked -p sim-server --quiet
cd "$ROOT_DIR"
mkdir -p "$OUT_DIR"
# Keep user files and parallel smoke runs separate.
WORK_DIR="$(mktemp -d "$OUT_DIR/run.XXXXXXXX")"
SIM_SERVER_PORT="$PORT" SIM_PERSIST_MODE=step SIM_RUN_DIR="$WORK_DIR" SIM_SCENARIO_DIR="$ROOT_DIR/scenarios" \
  ./rust/target/debug/sim-server &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  rm -rf -- "$WORK_DIR"
}
trap cleanup EXIT

ready=false
for _ in $(seq 1 40); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Simulation server exited before becoming healthy" >&2
    exit 1
  fi
  if curl --noproxy 127.0.0.1 -fsS "http://127.0.0.1:${PORT}/health" | grep -q '"ok"'; then
    ready=true
    break
  fi
  sleep 0.25
done
if [[ "$ready" != true ]]; then
  echo "Simulation server did not become healthy" >&2
  exit 1
fi

RUN_JSON=$(python -m embodied_ai.cli run \
  --scenario survival_room \
  --seed 42 \
  --provider scripted \
  --reward-config configs/rewards/exploration-v1.json \
  --server-url "http://127.0.0.1:${PORT}" \
  --output "$WORK_DIR" | tail -n 1)

python - "$RUN_JSON" "$WORK_DIR" <<'PY'
import json
import sys
from pathlib import Path

run = json.loads(sys.argv[1])
assert run["outcome"] == "escaped" and run["steps"] == 25, run
replay = json.loads((Path(sys.argv[2]) / f"{run['run_id']}.replay.json").read_text(encoding="utf-8"))
assert len(replay["timeline"]) == len(replay["observations"]) == 26
assert len(replay["decisions"]) == len(replay["actions"]) == 25
assert [d["action"] for d in replay["decisions"]] == replay["actions"]
assert replay["snapshot"]["terminal_reason"] == "escaped"
print("Smoke test passed:", run["run_id"], "steps=", run["steps"])
PY
