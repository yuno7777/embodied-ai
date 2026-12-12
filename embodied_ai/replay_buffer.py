"""Fixed-memory NumPy ring replay buffer for deterministic off-policy RL."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TransitionBatch:
    """Contiguous float32/int64/bool mini-batch sampled from a ReplayBuffer."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    next_action_masks: np.ndarray


@dataclass(frozen=True)
class PrioritizedTransitionBatch(TransitionBatch):
    """Transition batch augmented with buffer indices and normalized IS weights."""

    indices: np.ndarray
    weights: np.ndarray


class ReplayBuffer:
    """Pre-allocated circular experience replay buffer with finite-value guards.

    Stores ``terminated`` (true world termination) rather than ``done`` so
    time-limit truncations continue to bootstrap in TD targets.
    """

    def __init__(self, capacity: int, obs_dim: int, num_actions: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if obs_dim < 1:
            raise ValueError("obs_dim must be >= 1")
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self._observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._terminated = np.zeros(capacity, dtype=np.bool_)
        self._next_action_masks = np.ones((capacity, num_actions), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def is_ready(self, batch_size: int) -> bool:
        return batch_size >= 1 and self._size >= batch_size

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        next_action_mask: np.ndarray | None = None,
    ) -> None:
        """Append one transition, rejecting non-finite values or shape mismatches."""
        obs = np.asarray(observation, dtype=np.float32)
        next_obs = np.asarray(next_observation, dtype=np.float32)
        if obs.shape != (self.obs_dim,) or next_obs.shape != (self.obs_dim,):
            raise ValueError(f"expected observation shape ({self.obs_dim},), got {obs.shape} and {next_obs.shape}")
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(next_obs)):
            raise ValueError("observations must be finite (no NaN or Inf)")
        if not isinstance(action, (int, np.integer)) or not (0 <= int(action) < self.num_actions):
            raise ValueError(f"action must be an integer in [0, {self.num_actions - 1}]")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        if next_action_mask is None:
            mask: float | np.ndarray = 1.0
        else:
            mask = np.asarray(next_action_mask, dtype=np.float32)
            if mask.shape != (self.num_actions,):
                raise ValueError(f"expected next_action_mask shape ({self.num_actions},), got {mask.shape}")
            if not np.all(np.isfinite(mask)):
                raise ValueError("next_action_mask must be finite")

        idx = self._ptr
        self._observations[idx] = obs
        self._actions[idx] = int(action)
        self._rewards[idx] = float(reward)
        self._next_observations[idx] = next_obs
        self._terminated[idx] = bool(terminated)
        self._next_action_masks[idx] = mask
        self._ptr = (idx + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> TransitionBatch:
        """Sample without replacement. NumPy integer indexing already makes independent copies."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self._size < batch_size:
            raise ValueError(f"cannot sample batch_size={batch_size} from buffer with size={self._size}")
        indices = rng.choice(self._size, size=batch_size, replace=False)
        return TransitionBatch(
            observations=self._observations[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_observations=self._next_observations[indices],
            terminated=self._terminated[indices],
            next_action_masks=self._next_action_masks[indices],
        )

    def memory_bytes(self) -> int:
        """Return total NumPy storage allocated by this buffer in bytes."""
        return (
            self._observations.nbytes
            + self._actions.nbytes
            + self._rewards.nbytes
            + self._next_observations.nbytes
            + self._terminated.nbytes
            + self._next_action_masks.nbytes
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            capacity=np.int64(self.capacity),
            obs_dim=np.int64(self.obs_dim),
            num_actions=np.int64(self.num_actions),
            ptr=np.int64(self._ptr),
            size=np.int64(self._size),
            observations=self._observations[: self._size],
            actions=self._actions[: self._size],
            rewards=self._rewards[: self._size],
            next_observations=self._next_observations[: self._size],
            terminated=self._terminated[: self._size],
            next_action_masks=self._next_action_masks[: self._size],
        )
        return path


class _SumTree:
    """Proportional masses. Unused leaves have zero probability."""

    def __init__(self, capacity: int) -> None:
        self.offset = 1 << (capacity - 1).bit_length()
        self.nodes = np.zeros(2 * self.offset, dtype=np.float64)

    def set(self, indices: np.ndarray, masses: np.ndarray) -> None:
        nodes = self.nodes
        positions = self.offset + indices
        nodes[positions] = masses
        while positions[0] > 1:
            positions //= 2
            left = positions * 2
            nodes[positions] = nodes[left] + nodes[left + 1]

    def put(self, index: int, mass: float) -> None:
        i = self.offset + index
        nodes = self.nodes
        nodes[i] = mass
        while i > 1:
            i //= 2
            nodes[i] = nodes[2 * i] + nodes[2 * i + 1]

    def sample(self, size: int, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        total = self.nodes[1]
        leaves = self.nodes[self.offset : self.offset + size]
        if not np.isfinite(total) or total <= 0:
            return rng.choice(size, count, replace=False), np.full(count, 1.0 / size)
        # Rejection of duplicates gives sequential sampling without replacement.
        # Use a bounded dense fallback for highly concentrated distributions.
        positions = np.ones(count, dtype=np.int64)
        residual = rng.random(count) * total
        while positions[0] < self.offset:
            positions *= 2
            left = self.nodes[positions]
            right = (residual >= left) & (self.nodes[positions + 1] > 0)
            residual -= right * left
            positions += right
        selected = positions - self.offset
        _, first = np.unique(selected, return_index=True)
        if len(first) != count:
            selected = selected[np.sort(first)]
            remaining = leaves.copy()
            remaining[selected] = 0
            remaining /= remaining.sum()
            more = rng.choice(size, count - len(first), replace=False, p=remaining)
            selected = np.concatenate((selected, more))
        return selected, leaves[selected] / total


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional Prioritized Experience Replay (PER) with annealed IS weights.

    Sampling probability is ``P(i) = p_i^alpha / sum_k(p_k^alpha)``.
    Importance-sampling weights are normalized by the batch maximum so updates
    never exceed the unscaled step size.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        num_actions: int,
        *,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_frames: int = 10_000,
        priority_eps: float = 1e-5,
    ) -> None:
        super().__init__(capacity=capacity, obs_dim=obs_dim, num_actions=num_actions)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not 0.0 <= beta_start <= beta_end <= 1.0:
            raise ValueError("beta_start must be <= beta_end in [0, 1]")
        if beta_frames < 1:
            raise ValueError("beta_frames must be >= 1")
        if priority_eps <= 0.0 or not np.isfinite(priority_eps):
            raise ValueError("priority_eps must be positive and finite")
        self.alpha = float(alpha)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.beta_frames = int(beta_frames)
        self.priority_eps = float(priority_eps)
        self._priorities = np.zeros(capacity, dtype=np.float64)
        # At small capacities NumPy's dense sampler costs less than tree traversal.
        self._tree = _SumTree(capacity) if capacity >= 16384 else None
        self._max_priority = 1.0
        self._sample_calls = 0

    @property
    def current_beta(self) -> float:
        frac = min(1.0, self._sample_calls / float(self.beta_frames))
        return self.beta_start + frac * (self.beta_end - self.beta_start)

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        next_action_mask: np.ndarray | None = None,
    ) -> None:
        idx = self._ptr
        super().add(observation, action, reward, next_observation, terminated, next_action_mask)
        self._priorities[idx] = self._max_priority
        if self._tree is not None:
            self._tree.put(idx, max(self._max_priority, self.priority_eps) ** self.alpha)

    def sample(self, batch_size: int, rng: np.random.Generator) -> PrioritizedTransitionBatch:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self._size < batch_size:
            raise ValueError(f"cannot sample batch_size={batch_size} from buffer with size={self._size}")
        self._sample_calls += 1
        if self._tree is not None and self._size >= 16384:
            indices, selected_probs = self._tree.sample(self._size, batch_size, rng)
        else:
            active = self._priorities[: self._size]
            scaled = np.power(np.maximum(active, self.priority_eps), self.alpha)
            total = float(np.sum(scaled))
            probs = scaled / total if np.isfinite(total) and total > 0 else np.full(self._size, 1.0 / self._size)
            indices = rng.choice(self._size, size=batch_size, replace=False, p=probs)
            selected_probs = probs[indices]
        raw_weights = np.power(self._size * selected_probs, -self.current_beta)
        max_w = float(np.max(raw_weights))
        weights = (raw_weights / max_w if max_w > 0.0 else np.ones_like(raw_weights)).astype(np.float32)
        return PrioritizedTransitionBatch(
            observations=self._observations[indices],
            actions=self._actions[indices],
            rewards=self._rewards[indices],
            next_observations=self._next_observations[indices],
            terminated=self._terminated[indices],
            next_action_masks=self._next_action_masks[indices],
            indices=indices.astype(np.int64, copy=False),
            weights=weights,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        idx = np.asarray(indices, dtype=np.int64)
        errors = np.asarray(td_errors, dtype=np.float64)
        if idx.shape != errors.shape or idx.ndim != 1:
            raise ValueError("indices and td_errors must be 1-D arrays of equal length")
        if not np.all(np.isfinite(errors)):
            raise ValueError("td_errors must be finite")
        if not idx.size:
            return
        if np.any(idx < 0) or np.any(idx >= self._size):
            raise ValueError("priority indices must refer to active transitions")
        new_priorities = np.abs(errors) + self.priority_eps
        self._priorities[idx] = new_priorities
        if self._tree is not None:
            self._tree.set(idx, self._priorities[idx] ** self.alpha)
        self._max_priority = max(self._max_priority, float(np.max(new_priorities)))

    def memory_bytes(self) -> int:
        return super().memory_bytes() + self._priorities.nbytes + (self._tree.nodes.nbytes if self._tree is not None else 0)


class NStepTransitionAccumulator:
    """Computes n-step discounted returns and pushes transitions into any ReplayBuffer.

    Respects Gymnasium ``terminated`` vs ``truncated`` boundaries: ``terminated``
    stops reward accumulation and marks the emitted transition terminal;
    ``truncated`` flushes the remaining partial returns as non-terminal so TD
    targets continue to bootstrap.
    """

    def __init__(self, target_buffer: ReplayBuffer, *, n_step: int = 3, discount: float = 0.95) -> None:
        if n_step < 1:
            raise ValueError("n_step must be >= 1")
        if not 0.0 <= discount <= 1.0:
            raise ValueError("discount must be in [0, 1]")
        self.target_buffer = target_buffer
        self.n_step = int(n_step)
        self.discount = float(discount)
        self._queue: list[tuple[np.ndarray, int, float, np.ndarray, bool, np.ndarray | None]] = []

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool = False,
        next_action_mask: np.ndarray | None = None,
    ) -> int:
        """Append one step; returns number of n-step transitions pushed to target_buffer."""
        self._queue.append((observation, action, float(reward), next_observation, bool(terminated), next_action_mask))
        pushed = 0
        if len(self._queue) >= self.n_step:
            self._emit_oldest()
            pushed += 1
        if terminated or truncated:
            pushed += self.flush()
        return pushed

    def _emit_oldest(self) -> None:
        obs0, act0, _, _, _, _ = self._queue[0]
        ret = 0.0
        gamma = 1.0
        last_next_obs = self._queue[0][3]
        last_term = False
        last_mask = self._queue[0][5]
        for _, _, r_k, next_obs_k, term_k, mask_k in self._queue[: self.n_step]:
            ret += gamma * r_k
            gamma *= self.discount
            last_next_obs = next_obs_k
            last_term = term_k
            last_mask = mask_k
            if term_k:
                break
        self.target_buffer.add(
            observation=obs0,
            action=act0,
            reward=ret,
            next_observation=last_next_obs,
            terminated=last_term,
            next_action_mask=last_mask,
        )
        self._queue.pop(0)

    def flush(self) -> int:
        """Emit all remaining buffered transitions at an episode boundary."""
        pushed = 0
        while self._queue:
            self._emit_oldest()
            pushed += 1
        return pushed
