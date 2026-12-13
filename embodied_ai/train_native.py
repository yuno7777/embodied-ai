"""Batched Double DQN and masked PPO on the public, fixed-size native observation ABI."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .native_rollouts import DIM, Batch, NativeRollouts, feature_dim
from .observation_encoder import NUM_DISCRETE_ACTIONS as ACTIONS


@dataclass(frozen=True)
class TrainConfig:
    algorithm: str = "dqn"
    envs: int = 32
    workers: int = 1
    distributed: bool = False
    seed: int = 42
    device: str = "auto"
    amp: str = "auto"
    batch: int = 0
    capacity: int = 16384
    horizon: int = 32
    epochs: int = 3
    gamma: float = 0.99
    lr: float = 3e-4
    physics: bool = False

    def __post_init__(self) -> None:
        if (
            self.algorithm not in {"dqn", "ppo"}
            or self.device not in {"auto", "cpu", "cuda"}
            or self.amp not in {"auto", "none", "bf16", "fp16"}
        ):
            raise ValueError("invalid algorithm, device or precision")
        if not (1 <= self.workers <= self.envs <= 8000) or self.envs % self.workers:
            raise ValueError("use 1 to 8000 environments split evenly across workers")
        if (
            self.seed < 0
            or self.batch < 0
            or min(self.horizon, self.epochs, self.capacity) < 1
            or not 0 <= self.gamma <= 1
            or not 0 < self.lr <= 1
        ):
            raise ValueError("invalid training settings")
        if self.algorithm == "dqn" and self.capacity < max(self.envs, self.batch):
            raise ValueError("capacity must fit both one tick and one minibatch")


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('install the optional training dependencies with pip install -e ".[ml]"') from exc
    return torch


def _save(path: Path, payload: dict[str, Any]) -> None:
    """Replace the previous checkpoint only after closing the successful write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            _torch().save(payload, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class Ring:
    """Uniform replay kept on the CPU. Save only initialized rows in physical order."""

    def __init__(self, capacity: int, dim: int = DIM):
        self.dim = dim
        self.capacity = capacity
        self.size = self.ptr = 0
        self._sample: np.ndarray | None = None
        self.rows = np.empty((capacity, 2 * dim + ACTIONS + 3), dtype=np.float32)

    def append(self, old: Batch, actions: np.ndarray, new: Batch) -> None:
        dim = self.dim
        n = len(actions)
        if n > self.capacity:
            raise ValueError("tick exceeds replay capacity")
        # Write contiguous ranges, splitting only when the ring wraps.
        start = 0
        while start < n:
            pos = (self.ptr + start) % self.capacity
            count = min(n - start, self.capacity - pos)
            rows = self.rows[pos : pos + count]
            src = slice(start, start + count)
            rows[:, :dim] = old.features[src]
            rows[:, dim : 2 * dim] = new.features[src]
            rows[:, 2 * dim : -3] = new.masks[src]
            rows[:, -3] = actions[src]
            rows[:, -2] = new.rewards[src]
            rows[:, -1] = new.terminated[src]
            start += count
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, rng: np.random.Generator, batch: int) -> np.ndarray:
        """Borrowed until the next sample. All updates finish before reuse."""
        indices = rng.choice(self.size, batch, replace=False)
        if self._sample is None or len(self._sample) != batch:
            self._sample = np.empty((batch, self.rows.shape[1]), dtype=self.rows.dtype)
        # choice guarantees valid indices. The default raise mode buffers output.
        np.take(self.rows, indices, axis=0, out=self._sample, mode="clip")
        return self._sample

    def state(self) -> dict[str, Any]:
        return {"rows": _torch().from_numpy(self.rows[: self.size]), "ptr": self.ptr}

    def restore(self, state: dict[str, Any]) -> None:
        self.size = len(state["rows"])
        self.ptr = int(state["ptr"])
        if self.size > self.capacity or not 0 <= self.ptr < self.capacity or (self.size < self.capacity and self.ptr != self.size):
            raise ValueError("invalid replay checkpoint")
        self.rows[: self.size] = state["rows"].numpy()


def _masked(logits: Any, masks: Any) -> Any:
    # Apply the sentinel in fp32, including under CUDA fp16 autocast.
    return logits.float().masked_fill(masks <= 0.5, -1e9)


def _gae(torch: Any, rewards: Any, values: Any, next_values: Any, terminal: Any, timeout: Any, gamma: float) -> Any:
    """Timeouts bootstrap from their actual successor but stop the recursive trace."""
    deltas = rewards + gamma * (~terminal) * next_values - values
    continuation = ~(terminal | timeout)
    adv = torch.empty_like(deltas)
    carry = torch.zeros_like(deltas[0])
    for t in reversed(range(len(deltas))):
        carry = deltas[t] + gamma * 0.95 * continuation[t] * carry
        adv[t] = carry
    return adv


def policy_network(cfg: TrainConfig) -> Any:
    nn = _torch().nn
    return nn.Sequential(
        nn.Linear(feature_dim(cfg.physics), 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, ACTIONS + int(cfg.algorithm == "ppo")),
    )


class Learner:
    def __init__(self, cfg: TrainConfig):
        torch = _torch()
        self.torch = torch
        self.cfg = cfg
        self.cuda = cfg.device == "cuda" or (cfg.device == "auto" and torch.cuda.is_available())
        if self.cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available")
        self.device = "cuda" if self.cuda else "cpu"
        if not self.cuda and cfg.amp not in ("none", "auto"):
            raise ValueError("mixed precision requires CUDA")
        self.precision = cfg.amp
        if cfg.amp == "auto":
            self.precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if self.cuda else "none"
        if self.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("device does not support bfloat16")
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.model = policy_network(cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.precision == "fp16")
        self.target: Any = None
        self.replay = None
        if cfg.algorithm == "dqn":
            self.target = policy_network(cfg).to(self.device).requires_grad_(False)
            self.target.load_state_dict(self.model.state_dict())
            self.replay = Ring(cfg.capacity, feature_dim(cfg.physics))
        # Keep replay on host. Limit automatic minibatches using a conservative
        # working-set estimate for this fixed MLP, leaving room for other processes.
        self.batch = cfg.batch or 64
        if not cfg.batch and self.cuda:
            free, _ = torch.cuda.mem_get_info()
            budget = max(1, min(1024, free // (8 * 256 * 1024)))
            self.batch = 1 << (budget.bit_length() - 1)
        self.batch = min(self.batch, cfg.capacity if self.replay is not None else cfg.envs * cfg.horizon)
        self.steps = self.updates = self.episodes = 0
        self.loss_sum = torch.zeros((), device=self.device)

    def tensor(self, value: Any) -> Any:
        return self.torch.as_tensor(value, device=self.device)

    def forward(self, x: Any, *, target: bool = False) -> Any:
        t = self.torch
        if self.precision == "none" and not t.is_autocast_enabled(self.device):
            return (self.target if target else self.model)(x)
        with t.amp.autocast(self.device, dtype=t.bfloat16 if self.precision == "bf16" else t.float16, enabled=self.precision != "none"):
            return (self.target if target else self.model)(x).float()

    def optimize(self, loss: Any) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        self.torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=self.precision != "fp16")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.loss_sum += loss.detach()
        self.updates += 1

    def dqn_tick(self, env: NativeRollouts, old: Batch) -> Batch:
        t = self.torch
        replay = self.replay
        assert replay is not None and self.target is not None
        with t.no_grad():
            masks = self.tensor(old.masks)
            q = _masked(self.forward(self.tensor(old.features)), masks)
            eps = max(0.05, 1 - self.steps / 50000)
            explore = t.rand(len(q), device=self.device) < eps
            random_actions = _masked(t.rand_like(q), masks).argmax(1)
            actions = t.where(explore, random_actions, q.argmax(1)).cpu().numpy()
        # At most one in-flight tick. Optimize from the previous replay contents
        # while the sim runs, then commit this batch before sampling again.
        env.step_async(actions)
        if replay.size >= self.batch:
            data = self.tensor(replay.sample(self.rng, self.batch))
            dim = replay.dim
            states, successors, masks = data[:, :dim], data[:, dim : 2 * dim], data[:, 2 * dim : -3]
            with t.no_grad():
                best = _masked(self.forward(successors), masks).argmax(1, keepdim=True)
                q_next = self.forward(successors, target=True).gather(1, best).squeeze(1)
                target = data[:, -2] + self.cfg.gamma * (1 - data[:, -1]) * q_next
            estimates = self.forward(states).gather(1, data[:, -3:-2].long()).squeeze(1)
            self.optimize(t.nn.functional.smooth_l1_loss(estimates, target))
            with t.no_grad():
                for dst, src in zip(self.target.parameters(), self.model.parameters(), strict=True):
                    dst.lerp_(src, 0.01)
        out = env.step_wait()
        replay.append(old, actions, out)
        self.episodes += int((out.terminated | out.truncated).sum())
        self.steps += len(actions)
        return env.reset_done()

    def ppo_rollout(self, env: NativeRollouts, obs: Batch) -> Batch:
        t = self.torch
        cfg = self.cfg
        records = []
        timeouts = []
        with t.no_grad():
            for tick in range(cfg.horizon):
                x, m = self.tensor(obs.features), self.tensor(obs.masks)
                pred = self.forward(x)
                dist = t.distributions.Categorical(logits=_masked(pred[:, :-1], m), validate_args=False)
                actions = dist.sample()
                env.step_async(actions.cpu().numpy())
                old_logp = dist.log_prob(actions)
                out = env.step_wait()
                # The next policy call supplies the successor value except at
                # a timeout (reset replaces it) or the end of this rollout.
                if tick + 1 < cfg.horizon and out.truncated.any():
                    # Keep full lane width for consistent matrix kernels on sparse timeouts.
                    timeouts.append((tick, out.features))
                records.append(
                    (
                        x,
                        m,
                        actions,
                        old_logp,
                        pred[:, -1],
                        self.tensor(out.rewards),
                        self.tensor(out.terminated),
                        self.tensor(out.truncated),
                    )
                )
                self.steps += len(actions)
                self.episodes += int((out.terminated | out.truncated).sum())
                obs = env.reset_done()
            states, masks, acts, logp, values, rews, terms, truncs = (t.stack(col) for col in zip(*records, strict=True))
            v_next = t.empty_like(values)
            v_next[:-1] = values[1:]
            for tick, features in timeouts:
                v_next[tick] = self.forward(self.tensor(features))[:, -1]
            v_next[-1] = self.forward(self.tensor(out.features))[:, -1]
            adv = _gae(t, rews, values, v_next, terms, truncs, cfg.gamma)
            returns = (adv + values).flatten()
            adv = (adv.flatten() - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            states, masks, acts, logp = (a.flatten(0, 1) for a in (states, masks, acts, logp))
        for _ in range(cfg.epochs):
            for idx in t.randperm(len(acts), device=self.device).split(self.batch):
                pred = self.forward(states[idx])
                dist = t.distributions.Categorical(logits=_masked(pred[:, :-1], masks[idx]), validate_args=False)
                ratio = (dist.log_prob(acts[idx]) - logp[idx]).exp()
                surrogate = t.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
                loss = -surrogate.mean() + 0.5 * (pred[:, -1] - returns[idx]).square().mean() - 0.01 * dist.entropy().mean()
                self.optimize(loss)
        return obs

    def save(self, path: Path, env: NativeRollouts) -> None:
        t = self.torch
        _save(
            path,
            dict(
                version=1,
                torch_threads=t.get_num_threads(),
                config=asdict(self.cfg),
                device=self.device,
                precision=self.precision,
                batch=self.batch,
                model=self.model.state_dict(),
                target=self.target.state_dict() if self.target is not None else None,
                replay=self.replay.state() if self.replay else None,
                optimizer=self.optimizer.state_dict(),
                scaler=self.scaler.state_dict(),
                steps=self.steps,
                updates=self.updates,
                episodes=self.episodes,
                worlds=env.state(),
                torch_rng=t.get_rng_state(),
                cuda_rng=t.cuda.get_rng_state() if self.cuda else None,
                numpy_rng=self.rng.bit_generator.state,
            ),
        )

    def restore(self, path: Path, env: NativeRollouts) -> Batch:
        t = self.torch
        saved = t.load(path, weights_only=True, map_location="cpu")
        if (
            saved["version"] != 1
            or {"physics": False, **saved["config"]} != asdict(self.cfg)
            or (saved["device"], saved["precision"]) != (self.device, self.precision)
        ):
            raise ValueError("resume requires the same training configuration, device and precision")
        if not self.cuda and saved.get("torch_threads", t.get_num_threads()) != t.get_num_threads():
            raise ValueError(f"resume CPU training with --threads {saved['torch_threads']} to match the checkpoint")
        self.batch = saved["batch"]
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scaler.load_state_dict(saved["scaler"])
        if self.replay is not None:
            self.target.load_state_dict(saved["target"])
            self.replay.restore(saved["replay"])
        self.steps, self.updates, self.episodes = saved["steps"], saved["updates"], saved["episodes"]
        self.rng.bit_generator.state = saved["numpy_rng"]
        t.set_rng_state(saved["torch_rng"])
        if self.cuda:
            t.cuda.set_rng_state(saved["cuda_rng"])
        return env.reset(saved["worlds"])


def train(
    cfg: TrainConfig,
    steps: int,
    *,
    checkpoint: Path | None = None,
    resume: Path | None = None,
    save_every: int = 0,
    init_clone: Path | None = None,
) -> dict[str, Any]:
    """Train for additional steps. Checkpoints are written at complete update boundaries."""
    unit = cfg.envs * (cfg.horizon if cfg.algorithm == "ppo" else 1)
    if steps < 1 or steps % unit or save_every < 0 or (save_every and checkpoint is None):
        raise ValueError(f"steps must be a positive multiple of {unit}, periodic saving requires a checkpoint")
    if init_clone is not None:
        from .imitation import load_clone

        if resume is not None or not cfg.physics:
            raise ValueError("--init-clone requires --physics and a fresh run without --resume")
        clone, metadata = load_clone(init_clone)
        if metadata["kind"] != cfg.algorithm:
            raise ValueError("clone kind must match the training algorithm")
    learner = Learner(cfg)
    if init_clone is not None:
        learner.model.load_state_dict(clone.state_dict())
        if learner.target is not None:
            learner.target.load_state_dict(learner.model.state_dict())
    with NativeRollouts(cfg.envs, workers=cfg.workers, distributed=cfg.distributed, physics=cfg.physics) as env:
        obs = learner.restore(resume, env) if resume else env.reset([((cfg.seed + i) % 8000, []) for i in range(cfg.envs)])
        start_steps = learner.steps
        start_updates = learner.updates
        last_save = learner.steps
        started = time.perf_counter()
        for _ in range(steps // unit):
            obs = learner.dqn_tick(env, obs) if cfg.algorithm == "dqn" else learner.ppo_rollout(env, obs)
            if checkpoint and save_every and learner.steps - last_save >= save_every:
                if not math.isfinite(learner.loss_sum.item()):
                    raise FloatingPointError("non-finite training loss")
                learner.save(checkpoint, env)
                last_save = learner.steps
        loss = learner.loss_sum.item() / max(1, learner.updates - start_updates)
        if not math.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        if checkpoint and last_save != learner.steps:
            learner.save(checkpoint, env)
        elapsed = time.perf_counter() - started
    return dict(
        algorithm=cfg.algorithm,
        physics=cfg.physics,
        feature_dim=feature_dim(cfg.physics),
        torch_threads=learner.torch.get_num_threads(),
        device=learner.device,
        amp=learner.precision,
        batch=learner.batch,
        env_steps=learner.steps,
        optim_steps=learner.updates,
        completed_episodes=learner.episodes,
        mean_loss=loss,
        steps_per_sec=(learner.steps - start_steps) / elapsed,
        peak_vram_mib=learner.torch.cuda.max_memory_allocated() / 2**20 if learner.cuda else 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=["dqn", "ppo"])
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", choices=["auto", "none", "fp16", "bf16"], default="auto")
    for name in ("envs", "workers", "seed", "batch", "capacity", "horizon", "epochs"):
        parser.add_argument("--" + name, type=int, default=getattr(TrainConfig, name))
    parser.add_argument("--threads", type=int, help="PyTorch CPU threads (default 1 unless OMP_NUM_THREADS or MKL_NUM_THREADS is set)")
    parser.add_argument("--physics", action="store_true", help="train with terrain, momentum and weather sensors")
    parser.add_argument("--distributed", action="store_true", help="use torchrun with one learner and one or more Gloo workers")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save-every", type=int, default=0)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--init-clone", type=Path, help="initialize fresh physics training from a matching DQN or PPO clone")
    args = vars(parser.parse_args())
    threads = args.pop("threads")
    if threads is not None and threads < 1:
        parser.error("--threads must be positive")
    opts = {k: args.pop(k) for k in ("steps", "checkpoint", "save_every", "resume", "init_clone")}
    try:
        if threads is not None or not (os.getenv("OMP_NUM_THREADS") or os.getenv("MKL_NUM_THREADS")):
            _torch().set_num_threads(threads or 1)
        if args["distributed"]:
            _torch()
            import torch.distributed as dist

            from .distributed_rollouts import serve, stop_workers

            dist.init_process_group("gloo")
            try:
                args["workers"] = dist.get_world_size() - 1
                cfg = TrainConfig(**args)
                if dist.get_rank() != 0:
                    serve(cfg.envs // cfg.workers, cfg.physics)
                    return
                result = train(cfg, **opts)
                stop_workers(cfg.workers)
            finally:
                dist.destroy_process_group()
        else:
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                raise ValueError("use --distributed under torchrun to avoid concurrent checkpoint writers")
            result = train(TrainConfig(**args), **opts)
        print(json.dumps(result, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
