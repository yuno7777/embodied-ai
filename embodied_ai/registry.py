"""Experiment artifact registry indexing and safe local run pruning."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .experiments import load_experiment_manifest


def list_experiments(search_root: Path) -> list[dict[str, Any]]:
    """Discover and verify all immutable `*.experiment.json` manifests under `search_root`."""
    if not search_root.exists():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(search_root.rglob("*.experiment.json")):
        try:
            manifest = load_experiment_manifest(path)
            entries.append(
                {
                    "path": str(path),
                    "experiment_id": manifest.experiment_id,
                    "created_at": manifest.created_at,
                    "provider": manifest.provider,
                    "model": manifest.model,
                    "scenario_id": manifest.scenario_id,
                    "observation_mode": manifest.observation_mode,
                    "seed": manifest.seed,
                    "fingerprint": manifest.fingerprint(),
                    "valid": True,
                }
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            entries.append({"path": str(path), "valid": False, "error": str(error)})
    entries.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    return entries


def prune_old_runs(runs_dir: Path, *, keep_latest: int = 20, dry_run: bool = True) -> dict[str, Any]:
    """Prune oldest exported trajectory/replay/manifest files while retaining `keep_latest`."""
    if keep_latest < 0:
        raise ValueError("keep_latest must be >= 0")
    if not runs_dir.exists():
        return {"runs_dir": str(runs_dir), "dry_run": dry_run, "kept": 0, "pruned": []}
    candidates = [
        p
        for p in runs_dir.iterdir()
        if p.is_file() and p.name != ".gitkeep" and p.suffix in {".jsonl", ".parquet", ".json"}
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    to_keep = candidates[:keep_latest]
    to_prune = candidates[keep_latest:]
    if not dry_run:
        for path in to_prune:
            path.unlink(missing_ok=True)
    return {
        "runs_dir": str(runs_dir),
        "dry_run": dry_run,
        "kept": len(to_keep),
        "pruned": [str(p) for p in to_prune],
    }
