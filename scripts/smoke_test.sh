#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8096}"
OUT_DIR="${2:-data/smoke-ci}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$ROOT_DIR/rust"
cargo build -p sim-server --quiet
cd "$ROOT_DIR"

SIM_SERVER_PORT="$PORT" ./rust/target/debug/sim-server &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  rm -rf "$OUT_DIR"
}
trap cleanup EXIT

for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" | grep -q '"ok"'; then
    break
  fi
  sleep 0.25
done

RUN_JSON=$(python -m embodied_ai.cli run \
  --scenario survival_room \
  --seed 42 \
  --provider scripted \
  --reward-config configs/rewards/exploration-v1.json \
  --server-url "http://127.0.0.1:${PORT}" \
  --output "$OUT_DIR" | tail -n 1)

python -c "import json, sys; d = json.loads(sys.argv[1]); assert d['outcome'] == 'escaped', d; print('Smoke test passed:', d['run_id'], 'steps=', d['steps'])" "$RUN_JSON"
