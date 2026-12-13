"""Batched public observations for generated worlds, with explicit reset boundaries."""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Self

import numpy as np

from .observation_encoder import NUM_DISCRETE_ACTIONS, ObservationEncoder

DIM = ObservationEncoder().feature_dim
MASK_END = DIM + NUM_DISCRETE_ACTIONS
MOTION_FEATURES = (
    "offset_x",
    "offset_y",
    "velocity_x",
    "velocity_y",
    "stone",
    "mud",
    "ice",
    "contact",
    "north",
    "south",
    "east",
    "west",
    "rain",
    "night",
    "vision",
)


def feature_dim(physics: bool) -> int:
    return DIM + (len(MOTION_FEATURES) if physics else 0)


Trace = tuple[int, list[int]]


@dataclass(frozen=True)
class Batch:
    features: np.ndarray
    masks: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray

    @classmethod
    def unpack(cls, rows: np.ndarray, dim: int = DIM) -> Self:
        end = dim + NUM_DISCRETE_ACTIONS
        if rows.ndim != 2 or rows.shape[1] != end + 3:
            raise ValueError("native encoder layout mismatch, rebuild sim_py")
        return cls(rows[:, :dim], rows[:, dim:end], rows[:, -3], rows[:, -2].astype(bool), rows[:, -1].astype(bool))


def _new_env(size: int, mode: str, physics: bool = False) -> Any:
    try:
        from sim_py import PyEncodedVecEnv
    except ImportError as exc:
        raise RuntimeError("build sim_py 0.3 with maturin develop --release in rust/crates/sim-py") from exc
    if physics:
        try:
            return PyEncodedVecEnv(size, mode, physics=True)
        except TypeError as exc:
            raise RuntimeError("rebuild sim_py with python bootstrap.py --native for physics training") from exc
    return PyEncodedVecEnv(size, mode)


# Each spawned process owns a shard for its full lifetime. The parent owns all policy state.
_worker_env: Any = None


def _start_worker(size: int, mode: str, workers: int, physics: bool) -> None:
    global _worker_env
    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // workers)))
    _worker_env = _new_env(size, mode, physics)


def _worker_call(method: str, args: tuple[Any, ...]) -> Any:
    return getattr(_worker_env, method)(*args)


class NativeRollouts:
    """One Rayon batch or ordered shards in local or torchrun workers.

    step_wait returns the real successor even for truncations. reset_done returns
    fresh policy inputs separately, so bootstrapping never uses a reset state.
    """

    def __init__(self, num_envs: int, mode: str = "normal", workers: int = 1, *, distributed: bool = False, physics: bool = False):
        if not 1 <= workers <= num_envs or num_envs % workers:
            raise ValueError("workers must divide num_envs and be positive")
        if physics and mode != "normal":
            raise ValueError("physics requires normal observations")
        self.dim = feature_dim(physics)
        self.size = num_envs
        self.width = num_envs // workers
        self.workers = workers
        if distributed and mode != "normal":
            raise ValueError("torchrun workers currently use normal observation mode")
        self._remote = ThreadPoolExecutor(workers) if distributed else None
        self._env = _new_env(num_envs, mode, physics) if workers == 1 and not distributed else None
        self._pools = (
            [
                ProcessPoolExecutor(
                    1,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_start_worker,
                    initargs=(self.width, mode, workers, physics),
                )
                for _ in range(workers)
            ]
            if workers > 1 and not distributed
            else []
        )
        self._thread = ThreadPoolExecutor(1) if workers == 1 and not distributed else None
        self._pending: list[Future] = []
        self._last: Batch | None = None
        self._seeds = np.zeros(self.size, dtype=np.int64)

    def _call(self, worker: int, method: str, *args: Any) -> Future:
        if self._remote is not None:
            from .distributed_rollouts import request

            return self._remote.submit(request, worker + 1, self.width, method, args, self.dim)
        if self._thread is not None:
            return self._thread.submit(getattr(self._env, method), *args)
        return self._pools[worker].submit(_worker_call, method, args)

    def _idle(self) -> None:
        if self._pending:
            raise RuntimeError("call step_wait before accessing the batch")

    def reset(self, states: list[Trace]) -> Batch:
        self._idle()
        if len(states) != self.size:
            raise ValueError("expected one seed and trace per world")
        self._seeds = np.array([s for s, _ in states], dtype=np.int64)
        jobs = [self._call(i, "reset", list(range(self.width)), states[i * self.width : (i + 1) * self.width]) for i in range(self.workers)]
        self._last = self._collect(jobs)
        return self._last

    def _collect(self, jobs: list[Future]) -> Batch:
        rows = [job.result() for job in jobs]
        return Batch.unpack(rows[0] if len(rows) == 1 else np.concatenate(rows), self.dim)

    def state(self) -> list[Trace]:
        self._idle()
        jobs = [self._call(i, "state") for i in range(self.workers)]
        return [(seed, list(trace)) for job in jobs for seed, trace in job.result()]

    def step_async(self, actions: np.ndarray) -> None:
        self._idle()
        if self._last is None or np.any(self._last.terminated | self._last.truncated):
            raise RuntimeError("reset before stepping or after an episode ends")
        slots = np.asarray(actions)
        if slots.shape != (self.size,) or slots.dtype.kind not in "iu" or np.any((slots < 0) | (slots >= NUM_DISCRETE_ACTIONS)):
            raise ValueError("expected one discrete action per lane")
        if not np.all(self._last.masks[np.arange(self.size), slots]):
            raise ValueError("action masked in at least one lane")
        slots = slots.astype(np.int64, order="C", copy=True)
        self._pending = [self._call(i, "step", slots[i * self.width : (i + 1) * self.width]) for i in range(self.workers)]

    def step_wait(self) -> Batch:
        if not self._pending:
            raise RuntimeError("call step_async first")
        jobs, self._pending = self._pending, []
        self._last = None
        self._last = self._collect(jobs)
        return self._last

    def reset_done(self) -> Batch:
        """Cycle only through training seeds 0..7999. Leave each old batch untouched."""
        self._idle()
        batch = self._last
        if batch is None:
            raise RuntimeError("reset first")
        done = np.flatnonzero(batch.terminated | batch.truncated)
        if not done.size:
            return batch
        self._seeds[done] = (self._seeds[done] + self.size) % 8000
        jobs = []
        for worker in range(self.workers):
            idx = done[done // self.width == worker]
            if idx.size:
                jobs.append((idx, self._call(worker, "reset", (idx % self.width).tolist(), [(int(self._seeds[i]), []) for i in idx])))
        obs, masks = batch.features.copy(), batch.masks.copy()
        for idx, job in jobs:
            fresh = Batch.unpack(job.result(), self.dim)
            obs[idx], masks[idx] = fresh.features, fresh.masks
        self._last = Batch(obs, masks, np.zeros_like(batch.rewards), np.zeros_like(batch.terminated), np.zeros_like(batch.truncated))
        return self._last

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        if self._remote is not None:
            self._remote.shutdown(wait=True)
        for pool in self._pools:
            pool.shutdown(wait=True)
        if self._thread is not None:
            self._thread.shutdown(wait=True)
