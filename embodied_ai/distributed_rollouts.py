"""Torchrun/Gloo transport. Rank zero owns training, each other rank owns one shard.

Only integer actions and float observation matrices cross the per-step boundary.
Variable-length reset and recovery traces use length-prefixed integer tensors.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .native_rollouts import DIM, _new_env
from .observation_encoder import NUM_DISCRETE_ACTIONS

_STOP, _STEP, _RESET, _STATE = range(4)


def _pack(states: list[tuple[int, Any]]) -> list[int]:
    packed: list[int] = []
    for seed, trace in states:
        packed.extend((seed, len(trace)))
        packed.extend(trace)
    return packed


def _unpack(data: list[int]) -> list[tuple[int, list[int]]]:
    result = []
    pos = 0
    while pos < len(data):
        seed, length = data[pos : pos + 2]
        pos += 2
        if length < 0 or pos + length > len(data):
            raise ValueError("invalid trace length")
        result.append((seed, data[pos : pos + length]))
        pos += length
    return result


def request(rank: int, width: int, method: str, args: tuple[Any, ...], dim: int = DIM) -> Any:
    import torch
    import torch.distributed as dist

    if method == "step":
        dist.send(torch.tensor([_STEP, width, 0]), dst=rank)
        dist.send(torch.from_numpy(args[0]), dst=rank)
        count = width
    elif method == "reset":
        indices, states = args
        count = len(indices)
        data = indices + _pack(states)
        dist.send(torch.tensor([_RESET, count, len(data)]), dst=rank)
        dist.send(torch.tensor(data, dtype=torch.int64), dst=rank)
    elif method == "state":
        dist.send(torch.tensor([_STATE, 0, 0]), dst=rank)
        length = torch.empty(1, dtype=torch.int64)
        dist.recv(length, src=rank)
        payload = torch.empty(int(length.item()), dtype=torch.int64)
        dist.recv(payload, src=rank)
        return _unpack(payload.tolist())
    else:
        raise ValueError("invalid rollout request")
    output = torch.empty((count, dim + NUM_DISCRETE_ACTIONS + 3), dtype=torch.float32)
    dist.recv(output, src=rank)
    return output.numpy()


def serve(width: int, physics: bool = False) -> None:
    import torch
    import torch.distributed as dist

    env = _new_env(width, "normal", physics)
    while True:
        header = torch.empty(3, dtype=torch.int64)
        dist.recv(header, src=0)
        op, count, length = header.tolist()
        if op == _STOP:
            return
        if op == _STATE:
            payload = torch.tensor(_pack(env.state()), dtype=torch.int64)
            dist.send(torch.tensor([len(payload)]), dst=0)
            dist.send(payload, dst=0)
            continue
        if op == _STEP:
            actions = torch.empty(width, dtype=torch.int64)
            dist.recv(actions, src=0)
            rows = env.step(actions.numpy())
        elif op == _RESET:
            data = torch.empty(length, dtype=torch.int64)
            dist.recv(data, src=0)
            rows = env.reset(data[:count].tolist(), _unpack(data[count:].tolist()))
        else:
            raise ValueError("unexpected learner command")
        dist.send(torch.from_numpy(np.ascontiguousarray(rows)), dst=0)


def stop_workers(workers: int) -> None:
    import torch
    import torch.distributed as dist

    for rank in range(1, workers + 1):
        dist.send(torch.tensor([_STOP, 0, 0]), dst=rank)
