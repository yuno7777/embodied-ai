"""RL baselines (Tabular Q and MLP Q with replay buffer) operating strictly on public observations."""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .action_candidates import public_action_candidates
from .observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    EncodedEnvWrapper,
    ObservationEncoder,
    ObservationEncoderConfig,
    action_to_discrete_index,
    discrete_action_mask,
    resolve_discrete_action,
)
from .replay_buffer import ReplayBuffer, TransitionBatch
from .schemas import ActionRequest


def checkpoint_fingerprint(path: Path) -> str:
    """Return a content identity for an immutable policy artifact."""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _serialize_py_rng_state(state: tuple[Any, ...]) -> list[Any]:
    version, internal, gauss_next = state
    return [int(version), list(internal), gauss_next]


def _deserialize_py_rng_state(raw: list[Any]) -> tuple[Any, ...]:
    version, internal, gauss_next = raw
    return (int(version), tuple(int(x) for x in internal), gauss_next)


def _episode_result(
    seed: int,
    step: int,
    total_reward: float,
    terminal_reason: str | None,
    info: dict[str, Any],
    control_elapsed_ms: float,
    reset_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Preserve evaluator-only metrics beside an episode without policy exposure."""
    metrics = info.get("evaluator", {}).get("metrics", {}) if isinstance(info.get("evaluator"), dict) else {}
    result: dict[str, Any] = {
        "seed": seed,
        "steps": step,
        "total_reward": total_reward,
        "terminal_reason": terminal_reason,
        "invalid_actions": metrics.get("invalid_actions"),
        "exploration_coverage": metrics.get("exploration_coverage"),
        "resource_efficiency": metrics.get("resource_efficiency"),
        "control_elapsed_ms": round(control_elapsed_ms, 3),
    }
    if isinstance(reset_info, dict):
        for field in ("run_id", "scenario_id", "world_manifest", "reward_config", "observation_mode", "distribution"):
            if field in reset_info:
                result[field] = reset_info[field]
    return result


@dataclass(frozen=True)
class TabularQConfig:
    learning_rate: float = 0.2
    discount: float = 0.95
    epsilon: float = 0.2

    def __post_init__(self) -> None:
        if not 0 < self.learning_rate <= 1 or not 0 <= self.discount <= 1 or not 0 <= self.epsilon <= 1:
            raise ValueError("learning_rate, discount, and epsilon must be probabilities")


class TabularQPolicy:
    """A checkpointable Q-learning policy over compact, non-privileged observations.

    Object IDs are proposed only when a public observation makes the interaction
    geometrically valid; inventory actions use only public carried-item IDs.
    More capable policies can use the same environment contract with richer
    action proposal mechanisms.
    """

    name = "tabular_q"
    _actions = (
        ActionRequest(type="move", direction="north"),
        ActionRequest(type="move", direction="south"),
        ActionRequest(type="move", direction="east"),
        ActionRequest(type="move", direction="west"),
        ActionRequest(type="inspect"),
        ActionRequest(type="wait"),
    )
    _open_index = len(_actions)
    _pickup_index = len(_actions) + 1
    _use_item_index = len(_actions) + 2

    def __init__(self, config: TabularQConfig | None = None, seed: int = 0) -> None:
        self.config = config or TabularQConfig()
        self.q_values: dict[str, list[float]] = {}
        self.total_updates: int = 0
        self.random = random.Random(seed)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.random = random.Random(seed)

    @staticmethod
    def observation_key(observation: dict[str, Any]) -> str:
        agent = observation.get("agent", {})
        cells = []
        for cell in observation.get("visible_cells", []):
            relative = cell.get("relative_position", {})
            entities = sorted(
                (entity.get("type"), entity.get("state"))
                for entity in cell.get("entities", [])
                if isinstance(entity, dict)
            )
            cells.append((relative.get("x"), relative.get("y"), cell.get("terrain"), entities))
        compact = {
            "health": int(agent.get("health", 0)) // 25,
            "energy": int(agent.get("energy", 0)) // 25,
            "hydration": int(agent.get("hydration", 0)) // 25,
            "inventory": sorted(str(item) for item in agent.get("inventory", [])),
            "cells": sorted(cells),
        }
        return json.dumps(compact, sort_keys=True, separators=(",", ":"))

    def action_index(self, action: ActionRequest) -> int:
        if action.type == "open" and action.target_id:
            return self._open_index
        if action.type == "pickup" and action.item_id:
            return self._pickup_index
        if action.type == "use_item" and action.item_id:
            return self._use_item_index
        try:
            return self._actions.index(action)
        except ValueError as error:
            raise ValueError("action is outside the tabular baseline action set") from error

    @property
    def _action_count(self) -> int:
        return len(self._actions) + 3

    def _values(self, state: str, *, create: bool = True) -> list[float]:
        values = self.q_values.get(state)
        if values is None:
            return [0.0] * self._action_count if not create else self.q_values.setdefault(state, [0.0] * self._action_count)
        if not create:
            return values
        values.extend([0.0] * (self._action_count - len(values)))
        return values

    def _candidate_actions(self, observation: dict[str, Any]) -> list[tuple[int, ActionRequest]]:
        return [(self.action_index(action), action) for action in public_action_candidates(observation)]

    @staticmethod
    def _value_at(values: list[float], index: int) -> float:
        """Read older, short checkpoint vectors without modifying them."""
        return values[index] if index < len(values) else 0.0

    def _available_actions(self, observation: dict[str, Any]) -> list[tuple[int, ActionRequest]]:
        allowed = set(observation.get("allowed_action_types", []))
        return [(index, action) for index, action in self._candidate_actions(observation) if action.type in allowed]

    def _greedy_action(self, observation: dict[str, Any]) -> ActionRequest:
        state = self.observation_key(observation)
        available = self._available_actions(observation)
        if not available:
            return ActionRequest(type="wait")
        values = self._values(state, create=False)
        best = max(self._value_at(values, index) for index, _ in available)
        return next(action for index, action in available if self._value_at(values, index) == best)

    def act_greedy(self, observation: dict[str, Any]) -> ActionRequest:
        """Public read-only greedy action path for deterministic evaluation."""
        return self._greedy_action(observation)

    def act(self, observation: dict[str, Any]) -> ActionRequest:
        available = self._available_actions(observation)
        if not available:
            return ActionRequest(type="wait")
        if self.random.random() < self.config.epsilon:
            return self.random.choice(available)[1]
        return self._greedy_action(observation)

    def update(
        self,
        observation: dict[str, Any],
        action: ActionRequest,
        reward: float,
        next_observation: dict[str, Any],
        terminated: bool,
    ) -> None:
        state, next_state = self.observation_key(observation), self.observation_key(next_observation)
        index = self.action_index(action)
        values = self._values(state)
        next_available = self._available_actions(next_observation)
        next_values = self._values(next_state)
        bootstrap = max((self._value_at(next_values, next_index) for next_index, _ in next_available), default=0.0)
        target = reward if terminated else reward + self.config.discount * bootstrap
        values[index] += self.config.learning_rate * (target - values[index])
        self.total_updates += 1

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "config": asdict(self.config),
            "q_values": self.q_values,
            "total_updates": self.total_updates,
            "rng_state": _serialize_py_rng_state(self.random.getstate()),
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path, seed: int = 0) -> TabularQPolicy:
        return cls.from_checkpoint(json.loads(path.read_text(encoding="utf-8")), seed)

    @classmethod
    def from_checkpoint(cls, payload: dict[str, Any], seed: int = 0) -> TabularQPolicy:
        if payload.get("version") != 1 or not isinstance(payload.get("q_values"), dict):
            raise ValueError("unsupported tabular Q checkpoint")
        policy = cls(TabularQConfig(**payload["config"]), seed)
        policy.q_values = {str(state): [float(value) for value in values] for state, values in payload["q_values"].items()}
        if isinstance(payload.get("total_updates"), int):
            policy.total_updates = payload["total_updates"]
        if isinstance(payload.get("rng_state"), list) and len(payload["rng_state"]) == 3:
            policy.random.setstate(_deserialize_py_rng_state(payload["rng_state"]))
        return policy


def train_tabular_q(
    environment_factory: Callable[[], Any],
    policy: TabularQPolicy,
    seeds: list[int],
    max_steps: int = 256,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Run online Q-learning episodes against an RL-style authoritative environment."""
    if not seeds or max_steps < 1:
        raise ValueError("training requires seeds and a positive max_steps")
    episodes = []
    with environment_factory() as environment:
        for seed in seeds:
            policy.reset(seed)
            if reset_options_for_seed:
                observation, reset_info = environment.reset(seed=seed, options=reset_options_for_seed(seed))
            else:
                observation, reset_info = environment.reset(seed=seed)
            total_reward = 0.0
            last_info: dict[str, Any] = {}
            started = time.perf_counter()
            for step in range(1, max_steps + 1):
                action = policy.act(observation)
                next_observation, reward, terminated, truncated, info = environment.step(action)
                last_info = info
                done = terminated or truncated
                # Gymnasium semantics: a truncation is a boundary imposed by
                # the runner, not a terminal state of the world, so Q-learning
                # must retain its bootstrap target.
                policy.update(observation, action, reward, next_observation, terminated=terminated)
                observation, total_reward = next_observation, total_reward + reward
                if done:
                    episodes.append(
                        _episode_result(
                            seed,
                            step,
                            total_reward,
                            info.get("terminal_reason"),
                            info,
                            (time.perf_counter() - started) * 1000,
                            reset_info,
                        )
                    )
                    break
            else:
                episodes.append(
                    _episode_result(
                        seed,
                        max_steps,
                        total_reward,
                        "trainer_step_limit",
                        last_info,
                        (time.perf_counter() - started) * 1000,
                        reset_info,
                    )
                )
    return episodes


def evaluate_tabular_q(
    environment_factory: Callable[[], Any],
    policy: TabularQPolicy,
    seeds: list[int],
    max_steps: int = 256,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a frozen greedy checkpoint without mutating its Q-values."""
    if not seeds or max_steps < 1:
        raise ValueError("evaluation requires seeds and a positive max_steps")
    episodes = []
    with environment_factory() as environment:
        for seed in seeds:
            if reset_options_for_seed:
                observation, reset_info = environment.reset(seed=seed, options=reset_options_for_seed(seed))
            else:
                observation, reset_info = environment.reset(seed=seed)
            total_reward = 0.0
            last_info: dict[str, Any] = {}
            started = time.perf_counter()
            for step in range(1, max_steps + 1):
                next_observation, reward, terminated, truncated, info = environment.step(policy._greedy_action(observation))
                last_info = info
                observation, total_reward = next_observation, total_reward + reward
                if terminated or truncated:
                    episodes.append(
                        _episode_result(
                            seed,
                            step,
                            total_reward,
                            info.get("terminal_reason"),
                            info,
                            (time.perf_counter() - started) * 1000,
                            reset_info,
                        )
                    )
                    break
            else:
                episodes.append(
                    _episode_result(
                        seed,
                        max_steps,
                        total_reward,
                        "evaluator_step_limit",
                        last_info,
                        (time.perf_counter() - started) * 1000,
                        reset_info,
                    )
                )
    return episodes


def evaluate_tabular_partitions(
    environment_factory: Callable[[], Any],
    policy: TabularQPolicy,
    partitions: dict[str, list[int]],
    max_steps: int = 256,
    reset_options_for_partition: Callable[[str, int], dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate one frozen checkpoint on explicit, disjoint seed distributions."""
    if set(partitions) != {"train", "validation", "test"}:
        raise ValueError("partitions must contain train, validation, and test")
    seeds = [seed for partition in partitions.values() for seed in partition]
    if not seeds or any(not isinstance(seed, int) or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("partition seeds must be non-negative, non-empty, and disjoint")

    def _options_for(partition_name: str) -> Callable[[int], dict[str, Any]] | None:
        if reset_options_for_partition is None:
            return None

        def _inner(seed: int) -> dict[str, Any]:
            return reset_options_for_partition(partition_name, seed)

        return _inner

    return {
        name: evaluate_tabular_q(environment_factory, policy, partition_seeds, max_steps, _options_for(name))
        for name, partition_seeds in sorted(partitions.items())
    }


@dataclass(frozen=True)
class MLPQConfig:
    """Configuration for the float32 NumPy MLP Q-network baseline."""

    obs_dim: int
    num_actions: int = NUM_DISCRETE_ACTIONS
    hidden_dim: int = 64
    learning_rate: float = 1e-3
    discount: float = 0.95
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 2000
    target_update_tau: float = 0.05
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.obs_dim < 1 or self.num_actions < 1 or self.hidden_dim < 1:
            raise ValueError("obs_dim, num_actions, and hidden_dim must be positive")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= self.discount <= 1:
            raise ValueError("discount must be in [0, 1]")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("epsilon_end must be <= epsilon_start in [0, 1]")
        if self.epsilon_decay_steps < 1:
            raise ValueError("epsilon_decay_steps must be >= 1")
        if not 0 < self.target_update_tau <= 1:
            raise ValueError("target_update_tau must be in (0, 1]")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")


class MLPQPolicy:
    """Deterministic float32 2-layer MLP Q-network with Adam, grad clipping,
    target network Polyak updates, and full checkpoint save/resume (weights +
    target weights + optimizer moments + scheduler step + RNG state).

    Runs cleanly on CPU with tiny fixed memory (<1 MB) and zero GPU/VRAM
    overhead, while enforcing strict shape and finite-value invariants.
    """

    name = "mlp_q"
    _PARAM_NAMES = ("w1", "b1", "w2", "b2")

    def __init__(self, config: MLPQConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.env_steps: int = 0
        self.optim_steps: int = 0

        # He initialization for ReLU hidden layer, small fan-in init for Q-head
        scale1 = np.float32(np.sqrt(2.0 / config.obs_dim))
        scale2 = np.float32(np.sqrt(1.0 / config.hidden_dim))
        self.params: dict[str, np.ndarray] = {
            "w1": (self.rng.standard_normal((config.obs_dim, config.hidden_dim)) * scale1).astype(np.float32),
            "b1": np.zeros(config.hidden_dim, dtype=np.float32),
            "w2": (self.rng.standard_normal((config.hidden_dim, config.num_actions)) * scale2).astype(np.float32),
            "b2": np.zeros(config.num_actions, dtype=np.float32),
        }
        self.target_params: dict[str, np.ndarray] = {k: v.copy() for k, v in self.params.items()}
        self.adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    @property
    def current_epsilon(self) -> float:
        frac = min(1.0, self.env_steps / float(self.config.epsilon_decay_steps))
        return self.config.epsilon_start + frac * (self.config.epsilon_end - self.config.epsilon_start)

    def forward(self, obs_batch: np.ndarray, *, use_target: bool = False) -> np.ndarray:
        """Compute Q-values of shape (B, num_actions) from (B, obs_dim) float32 batch."""
        x = np.asarray(obs_batch, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.config.obs_dim:
            raise ValueError(f"expected input shape (B, {self.config.obs_dim}), got {x.shape}")
        weights = self.target_params if use_target else self.params
        hidden = np.maximum(0.0, x @ weights["w1"] + weights["b1"])
        q_values = hidden @ weights["w2"] + weights["b2"]
        if not np.all(np.isfinite(q_values)):
            raise FloatingPointError("non-finite Q-values detected in forward pass")
        return q_values

    def select_action_index(self, encoded_obs: np.ndarray, action_mask: np.ndarray, *, greedy: bool = False) -> int:
        """Select a valid discrete action slot using masked epsilon-greedy exploration."""
        mask = np.asarray(action_mask, dtype=np.float32)
        valid_indices = np.flatnonzero(mask > 0.5)
        if valid_indices.size == 0:
            return 5  # wait fallback
        if not greedy and float(self.rng.random()) < self.current_epsilon:
            return int(self.rng.choice(valid_indices))
        q_values = self.forward(encoded_obs)[0]
        masked_q = np.where(mask > 0.5, q_values, -np.inf)
        return int(np.argmax(masked_q))

    def act_encoded(self, observation: dict[str, Any], encoded_obs: np.ndarray, action_mask: np.ndarray, *, greedy: bool = False) -> tuple[int, ActionRequest]:
        idx = self.select_action_index(encoded_obs, action_mask, greedy=greedy)
        return idx, resolve_discrete_action(observation, idx)

    def train_step(self, batch: TransitionBatch) -> dict[str, float]:
        """Run one Huber-loss TD backward pass with global L2 gradient clipping and Adam update."""
        x = batch.observations
        actions = batch.actions
        rewards = batch.rewards
        next_x = batch.next_observations
        terminated = batch.terminated.astype(np.float32)
        next_masks = batch.next_action_masks
        batch_size = x.shape[0]

        # Forward pass (online network)
        pre_hidden = x @ self.params["w1"] + self.params["b1"]
        hidden = np.maximum(0.0, pre_hidden)
        q_pred_all = hidden @ self.params["w2"] + self.params["b2"]
        row_indices = np.arange(batch_size)
        q_pred = q_pred_all[row_indices, actions]

        # Action-masked target Q-values (no gradient through target network)
        next_q_target = self.forward(next_x, use_target=True)
        masked_next_q = np.where(next_masks > 0.5, next_q_target, -1e9)
        next_max_q = np.max(masked_next_q, axis=1)
        next_max_q = np.where(np.any(next_masks > 0.5, axis=1), next_max_q, 0.0)
        targets = rewards + (1.0 - terminated) * self.config.discount * next_max_q

        # Smooth L1 (Huber) loss & gradient w.r.t. q_pred
        td_error = q_pred - targets
        abs_err = np.abs(td_error)
        huber = np.where(abs_err <= 1.0, 0.5 * td_error * td_error, abs_err - 0.5)
        loss = float(np.mean(huber))
        d_q_pred = np.clip(td_error, -1.0, 1.0) / float(batch_size)

        # Backprop through linear -> ReLU -> linear
        d_q_all = np.zeros_like(q_pred_all, dtype=np.float32)
        d_q_all[row_indices, actions] = d_q_pred.astype(np.float32)
        grad_w2 = hidden.T @ d_q_all
        grad_b2 = np.sum(d_q_all, axis=0)
        d_hidden = d_q_all @ self.params["w2"].T
        d_pre_hidden = d_hidden * (pre_hidden > 0.0).astype(np.float32)
        grad_w1 = x.T @ d_pre_hidden
        grad_b1 = np.sum(d_pre_hidden, axis=0)

        grads = {"w1": grad_w1, "b1": grad_b1, "w2": grad_w2, "b2": grad_b2}
        if any(not np.all(np.isfinite(g)) for g in grads.values()):
            raise FloatingPointError("non-finite gradients detected in backward pass")

        # Global L2 gradient norm clipping
        total_norm_sq = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = float(np.sqrt(total_norm_sq))
        clip_coef = min(1.0, self.config.max_grad_norm / (grad_norm + 1e-12))

        # Adam optimizer step
        self.optim_steps += 1
        t = self.optim_steps
        b1, b2, eps = self.config.adam_beta1, self.config.adam_beta2, self.config.adam_eps
        bc1 = 1.0 - b1**t
        bc2 = 1.0 - b2**t
        for name in self._PARAM_NAMES:
            g = (grads[name] * clip_coef).astype(np.float32)
            self.adam_m[name] = (b1 * self.adam_m[name] + (1.0 - b1) * g).astype(np.float32)
            self.adam_v[name] = (b2 * self.adam_v[name] + (1.0 - b2) * (g * g)).astype(np.float32)
            m_hat = self.adam_m[name] / bc1
            v_hat = self.adam_v[name] / bc2
            self.params[name] = (self.params[name] - self.config.learning_rate * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

        # Polyak soft target update
        tau = self.config.target_update_tau
        for name in self._PARAM_NAMES:
            self.target_params[name] = ((1.0 - tau) * self.target_params[name] + tau * self.params[name]).astype(np.float32)

        if any(not np.all(np.isfinite(p)) for p in self.params.values()):
            raise FloatingPointError("non-finite parameters detected after optimizer step")

        return {"loss": loss, "grad_norm": grad_norm, "clipped_grad_norm": grad_norm * clip_coef}

    def save(self, path: Path) -> Path:
        """Persist full training state: config, weights, target weights, Adam state, step counters, and RNG."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "algorithm": self.name,
            "config": asdict(self.config),
            "env_steps": self.env_steps,
            "optim_steps": self.optim_steps,
            "rng_state": self.rng.bit_generator.state,
            "params": {k: v.tolist() for k, v in self.params.items()},
            "target_params": {k: v.tolist() for k, v in self.target_params.items()},
            "adam_m": {k: v.tolist() for k, v in self.adam_m.items()},
            "adam_v": {k: v.tolist() for k, v in self.adam_v.items()},
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> MLPQPolicy:
        return cls.from_checkpoint(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_checkpoint(cls, payload: dict[str, Any]) -> MLPQPolicy:
        if payload.get("version") != 1 or payload.get("algorithm") != cls.name:
            raise ValueError("unsupported MLP Q checkpoint")
        policy = cls(MLPQConfig(**payload["config"]))
        policy.env_steps = int(payload["env_steps"])
        policy.optim_steps = int(payload["optim_steps"])
        if isinstance(payload.get("rng_state"), dict):
            policy.rng.bit_generator.state = payload["rng_state"]
        for name in cls._PARAM_NAMES:
            policy.params[name] = np.asarray(payload["params"][name], dtype=np.float32)
            policy.target_params[name] = np.asarray(payload["target_params"][name], dtype=np.float32)
            policy.adam_m[name] = np.asarray(payload["adam_m"][name], dtype=np.float32)
            policy.adam_v[name] = np.asarray(payload["adam_v"][name], dtype=np.float32)
        return policy


def train_mlp_q(
    environment_factory: Callable[[], Any],
    policy: MLPQPolicy,
    seeds: list[int],
    *,
    encoder: ObservationEncoder | None = None,
    num_frames: int = 1,
    replay_capacity: int = 4096,
    batch_size: int = 32,
    warmup_steps: int = 32,
    max_steps: int = 128,
    reward_scale: float = 1.0,
    reward_clip: float | None = None,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Train an MLPQPolicy with a fixed-memory replay buffer and frame-stacking wrapper."""
    if not seeds or max_steps < 1:
        raise ValueError("training requires seeds and a positive max_steps")
    obs_encoder = encoder or ObservationEncoder(ObservationEncoderConfig())
    expected_dim = obs_encoder.feature_dim * num_frames
    if policy.config.obs_dim != expected_dim:
        raise ValueError(f"policy obs_dim={policy.config.obs_dim} does not match encoded obs dim={expected_dim}")

    buffer = ReplayBuffer(capacity=replay_capacity, obs_dim=expected_dim, num_actions=policy.config.num_actions)
    episodes: list[dict[str, Any]] = []
    losses: list[float] = []
    grad_norms: list[float] = []

    with EncodedEnvWrapper(
        environment_factory(),
        encoder=obs_encoder,
        num_frames=num_frames,
        reward_scale=reward_scale,
        reward_clip=reward_clip,
    ) as env:
        for seed in seeds:
            options = reset_options_for_seed(seed) if reset_options_for_seed else None
            observation, reset_info = env.reset(seed=seed, options=options)
            encoded = reset_info["encoded_observation"]
            action_mask = reset_info["action_mask"]
            total_reward = 0.0
            last_info: dict[str, Any] = {}
            started = time.perf_counter()

            for step in range(1, max_steps + 1):
                action_idx, action_req = policy.act_encoded(observation, encoded, action_mask, greedy=False)
                policy.env_steps += 1
                next_obs, reward, terminated, truncated, info = env.step(action_req)
                next_encoded = info["encoded_observation"]
                next_mask = info["action_mask"]
                buffer.add(
                    observation=encoded,
                    action=action_idx,
                    reward=reward,
                    next_observation=next_encoded,
                    terminated=terminated,
                    next_action_mask=next_mask,
                )
                if policy.env_steps >= warmup_steps and buffer.is_ready(batch_size):
                    batch = buffer.sample(batch_size, policy.rng)
                    stats = policy.train_step(batch)
                    losses.append(stats["loss"])
                    grad_norms.append(stats["grad_norm"])

                last_info = info
                observation, encoded, action_mask = next_obs, next_encoded, next_mask
                total_reward += float(info.get("raw_reward", reward))
                if terminated or truncated:
                    episodes.append(
                        _episode_result(
                            seed,
                            step,
                            total_reward,
                            info.get("terminal_reason"),
                            info,
                            (time.perf_counter() - started) * 1000,
                            reset_info,
                        )
                    )
                    break
            else:
                episodes.append(
                    _episode_result(
                        seed,
                        max_steps,
                        total_reward,
                        "trainer_step_limit",
                        last_info,
                        (time.perf_counter() - started) * 1000,
                        reset_info,
                    )
                )

    summary = {
        "env_steps": float(policy.env_steps),
        "optim_steps": float(policy.optim_steps),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "replay_size": float(len(buffer)),
        "replay_memory_bytes": float(buffer.memory_bytes()),
    }
    return episodes, summary


__all__ = [
    "MLPQConfig",
    "MLPQPolicy",
    "TabularQConfig",
    "TabularQPolicy",
    "action_to_discrete_index",
    "checkpoint_fingerprint",
    "discrete_action_mask",
    "evaluate_tabular_partitions",
    "evaluate_tabular_q",
    "train_mlp_q",
    "train_tabular_q",
]
