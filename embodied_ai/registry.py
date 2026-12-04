"""Experiment artifact registry indexing and safe local run pruning."""
from __future__ import annotations

import json
import sqlite3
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


class ExperimentIndexDB:
    """Zero-dependency SQLite metadata index for local experiment manifests and multi-seed studies."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    fingerprint TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT,
                    scenario_id TEXT NOT NULL,
                    observation_mode TEXT NOT NULL,
                    seed INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_experiments_provider ON experiments(provider);
                CREATE INDEX IF NOT EXISTS idx_experiments_mode ON experiments(observation_mode);

                CREATE TABLE IF NOT EXISTS studies (
                    path TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    observation_mode TEXT NOT NULL,
                    config_fingerprint TEXT,
                    return_iqm REAL,
                    success_iqm REAL,
                    inference_hz REAL
                );
                CREATE INDEX IF NOT EXISTS idx_studies_algorithm ON studies(algorithm);
                """
            )

    def index_directory(self, search_root: Path) -> dict[str, int]:
        """Scan `search_root` and upsert valid experiment manifests and study reports into SQLite."""
        indexed_experiments = 0
        indexed_studies = 0
        invalid_entries = 0
        if not search_root.exists():
            return {"indexed_experiments": 0, "indexed_studies": 0, "invalid_entries": 0}

        with self._connect() as conn:
            for item in list_experiments(search_root):
                if not item.get("valid"):
                    invalid_entries += 1
                    continue
                conn.execute(
                    """
                    INSERT OR REPLACE INTO experiments
                        (fingerprint, experiment_id, path, created_at, provider, model, scenario_id, observation_mode, seed)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["fingerprint"],
                        item["experiment_id"],
                        item["path"],
                        item["created_at"],
                        item["provider"],
                        item.get("model"),
                        item["scenario_id"],
                        item["observation_mode"],
                        int(item["seed"]),
                    ),
                )
                indexed_experiments += 1

            for path in sorted(search_root.rglob("study_report.json")):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict) or "algorithm" not in raw:
                        continue
                    aggs = raw.get("aggregates") or {}
                    ret_iqm = (aggs.get("mean_episode_return") or {}).get("iqm")
                    succ_iqm = (aggs.get("success_rate") or {}).get("iqm")
                    hz = (aggs.get("inference_hz") or {}).get("mean")
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO studies
                            (path, experiment_name, algorithm, observation_mode, config_fingerprint, return_iqm, success_iqm, inference_hz)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(path),
                            str(raw.get("experiment_name", path.parent.name)),
                            str(raw["algorithm"]),
                            str(raw.get("observation_mode", "normal")),
                            raw.get("config_fingerprint"),
                            float(ret_iqm) if isinstance(ret_iqm, (int, float)) else None,
                            float(succ_iqm) if isinstance(succ_iqm, (int, float)) else None,
                            float(hz) if isinstance(hz, (int, float)) else None,
                        ),
                    )
                    indexed_studies += 1
                except (OSError, ValueError, json.JSONDecodeError):
                    invalid_entries += 1

        return {
            "indexed_experiments": indexed_experiments,
            "indexed_studies": indexed_studies,
            "invalid_entries": invalid_entries,
        }

    def query_experiments(
        self,
        *,
        provider: str | None = None,
        observation_mode: str | None = None,
        scenario_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if provider is not None:
            clauses.append("provider = ?")
            params.append(provider)
        if observation_mode is not None:
            clauses.append("observation_mode = ?")
            params.append(observation_mode)
        if scenario_id is not None:
            clauses.append("scenario_id = ?")
            params.append(scenario_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM experiments {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def query_studies(
        self,
        *,
        algorithm: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if algorithm is not None:
            clauses.append("algorithm = ?")
            params.append(algorithm)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM studies {where} ORDER BY return_iqm DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(row) for row in rows]
