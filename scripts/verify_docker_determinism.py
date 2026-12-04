"""Cross-machine / Docker vs. host determinism check using replay SHA-256 fingerprints."""
from __future__ import annotations

import argparse
import json
import sys

from embodied_ai.analysis import check_reproducibility
from embodied_ai.providers import ScriptedProvider
from embodied_ai.runner import RustRunClient, run_remote


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify bit-for-bit replay determinism across two sim-server endpoints.")
    parser.add_argument("--left-url", default="http://127.0.0.1:8080", help="First sim-server URL (e.g., host).")
    parser.add_argument("--right-url", default="http://127.0.0.1:8081", help="Second sim-server URL (e.g., Docker).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", default="survival_room")
    args = parser.parse_args()

    left_run = run_remote(ScriptedProvider(), args.seed, args.left_url, scenario_id=args.scenario)
    right_run = run_remote(ScriptedProvider(), args.seed, args.right_url, scenario_id=args.scenario)

    left_client = RustRunClient(args.left_url)
    right_client = RustRunClient(args.right_url)
    try:
        left_replay = left_client.replay(left_run.run_id)
        right_replay = right_client.replay(right_run.run_id)
    finally:
        left_client.close()
        right_client.close()

    verdict = check_reproducibility(left_replay, right_replay)
    print(json.dumps(verdict, indent=2))
    if not verdict["reproducible"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
