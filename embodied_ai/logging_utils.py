"""Pluggable experiment metric loggers (zero-dependency JSONL + optional W&B / TensorBoard)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol


class MetricLogger(Protocol):
    """Minimal structured metric logger interface for RL trainers and evaluators."""

    def log(self, metrics: dict[str, float | int | str], *, step: int) -> None: ...
    def close(self) -> None: ...


class JsonlMetricLogger:
    """Append-only JSONL metric logger with wall-clock timestamps."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def log(self, metrics: dict[str, float | int | str], *, step: int) -> None:
        record = {"step": int(step), "timestamp": round(time.time(), 3), **metrics}
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> JsonlMetricLogger:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class CompositeMetricLogger:
    """Fan-out logger forwarding metrics to multiple backends simultaneously."""

    def __init__(self, loggers: list[MetricLogger]) -> None:
        self.loggers = list(loggers)

    def log(self, metrics: dict[str, float | int | str], *, step: int) -> None:
        for logger in self.loggers:
            logger.log(metrics, step=step)

    def close(self) -> None:
        for logger in self.loggers:
            logger.close()


class TensorBoardMetricLogger:
    """Optional TensorBoard SummaryWriter adapter (requires ``tensorboard``)."""

    def __init__(self, log_dir: Path) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError("TensorBoard logger requires `torch` and `tensorboard`") from error
        self._writer = SummaryWriter(log_dir=str(log_dir))

    def log(self, metrics: dict[str, float | int | str], *, step: int) -> None:
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self._writer.add_scalar(key, float(value), step)

    def close(self) -> None:
        self._writer.close()


class WandbMetricLogger:
    """Optional Weights & Biases adapter (requires ``wandb``)."""

    def __init__(self, project: str, config: dict[str, Any] | None = None, name: str | None = None) -> None:
        try:
            import wandb  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError("W&B logger requires `wandb` (`pip install wandb`)") from error
        self._run = wandb.init(project=project, config=config, name=name)

    def log(self, metrics: dict[str, float | int | str], *, step: int) -> None:
        self._run.log(metrics, step=step)

    def close(self) -> None:
        self._run.finish()
