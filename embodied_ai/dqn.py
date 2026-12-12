"""Double / Dueling DQN baseline with Prioritized Experience Replay (pure NumPy)."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .learning import _episode_result
from .observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    EncodedEnvWrapper,
    ObservationEncoder,
    ObservationEncoderConfig,
    resolve_discrete_action,
)
from .replay_buffer import (
    NStepTransitionAccumulator,
    PrioritizedReplayBuffer,
    PrioritizedTransitionBatch,
    TransitionBatch,
)
from .schemas import ActionRequest
from .vec_env import VecEmbodiedEnv


@dataclass(frozen=True)
class DuelingDQNConfig:
    """Configuration for Double / Dueling DQN in float32 NumPy."""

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
    double_dqn: bool = True
    dueling: bool = True
    noisy_net: bool = False
    noisy_sigma_init: float = 0.25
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


class DuelingDQNPolicy:
    """Double/Dueling Q-network with IS-weighted Huber loss, Adam, L2 grad clipping,
    Polyak target updates, and full checkpoint save/resume (weights + target + Adam + RNG).
    """

    name = "dueling_dqn"
    _BASE_PARAMS = ("w1", "b1", "w_val", "b_val", "w_adv", "b_adv")
    _NOISY_PARAMS = ("w_adv_sigma", "b_adv_sigma")

    @staticmethod
    def _factorized_noise(size: int, rng: np.random.Generator) -> np.ndarray:
        raw = rng.standard_normal(size).astype(np.float32)
        return (np.sign(raw) * np.sqrt(np.abs(raw))).astype(np.float32)

    def __init__(self, config: DuelingDQNConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.env_steps: int = 0
        self.optim_steps: int = 0
        self._param_names: tuple[str, ...] = (
            self._BASE_PARAMS + self._NOISY_PARAMS if config.noisy_net else self._BASE_PARAMS
        )

        scale1 = np.float32(np.sqrt(2.0 / config.obs_dim))
        scale_h = np.float32(np.sqrt(1.0 / config.hidden_dim))
        self.params: dict[str, np.ndarray] = {
            "w1": (self.rng.standard_normal((config.obs_dim, config.hidden_dim)) * scale1).astype(np.float32),
            "b1": np.zeros(config.hidden_dim, dtype=np.float32),
            "w_val": (self.rng.standard_normal((config.hidden_dim, 1)) * scale_h).astype(np.float32),
            "b_val": np.zeros(1, dtype=np.float32),
            "w_adv": (self.rng.standard_normal((config.hidden_dim, config.num_actions)) * scale_h).astype(np.float32),
            "b_adv": np.zeros(config.num_actions, dtype=np.float32),
        }
        if config.noisy_net:
            sigma0 = np.float32(config.noisy_sigma_init / np.sqrt(config.hidden_dim))
            self.params["w_adv_sigma"] = np.full((config.hidden_dim, config.num_actions), sigma0, dtype=np.float32)
            self.params["b_adv_sigma"] = np.full(config.num_actions, sigma0, dtype=np.float32)
        self._eps_w = np.zeros((config.hidden_dim, config.num_actions), dtype=np.float32)
        self._eps_b = np.zeros(config.num_actions, dtype=np.float32)
        if config.noisy_net:
            self.reset_noise()
        self.target_params: dict[str, np.ndarray] = {k: v.copy() for k, v in self.params.items()}
        self.adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

    def reset_noise(self) -> None:
        """Resample factorized Gaussian exploration noise for NoisyNet layers."""
        if not self.config.noisy_net:
            return
        eps_in = self._factorized_noise(self.config.hidden_dim, self.rng)
        eps_out = self._factorized_noise(self.config.num_actions, self.rng)
        self._eps_w = np.outer(eps_in, eps_out).astype(np.float32)
        self._eps_b = eps_out.astype(np.float32)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    @property
    def current_epsilon(self) -> float:
        frac = min(1.0, self.env_steps / float(self.config.epsilon_decay_steps))
        return self.config.epsilon_start + frac * (self.config.epsilon_end - self.config.epsilon_start)

    def _effective_adv_weights(
        self, weights: dict[str, np.ndarray], *, noisy: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        if noisy and self.config.noisy_net:
            return (
                weights["w_adv"] + weights["w_adv_sigma"] * self._eps_w,
                weights["b_adv"] + weights["b_adv_sigma"] * self._eps_b,
            )
        return weights["w_adv"], weights["b_adv"]

    def _forward_components(
        self, obs_batch: np.ndarray, *, use_target: bool = False, noisy: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(obs_batch, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.config.obs_dim:
            raise ValueError(f"expected input shape (B, {self.config.obs_dim}), got {x.shape}")
        w = self.target_params if use_target else self.params
        pre_h = x @ w["w1"] + w["b1"]
        hidden = np.maximum(0.0, pre_h)
        values = hidden @ w["w_val"] + w["b_val"]  # (B, 1)
        w_adv_eff, b_adv_eff = self._effective_adv_weights(w, noisy=noisy and not use_target)
        advantages = hidden @ w_adv_eff + b_adv_eff  # (B, A)
        if self.config.dueling:
            q_values = values + (advantages - np.mean(advantages, axis=1, keepdims=True))
        else:
            q_values = advantages
        if not np.all(np.isfinite(q_values)):
            raise FloatingPointError("non-finite Q-values detected in DuelingDQN forward pass")
        return pre_h, hidden, values, advantages, q_values

    def forward(self, obs_batch: np.ndarray, *, use_target: bool = False, noisy: bool = False) -> np.ndarray:
        """Compute Q-values of shape (B, num_actions) from (B, obs_dim) float32 batch."""
        _, _, _, _, q_values = self._forward_components(obs_batch, use_target=use_target, noisy=noisy)
        return q_values

    def select_action_index(self, encoded_obs: np.ndarray, action_mask: np.ndarray, *, greedy: bool = False) -> int:
        mask = np.asarray(action_mask, dtype=np.float32)
        valid_indices = np.flatnonzero(mask > 0.5)
        if valid_indices.size == 0:
            return 5
        if not greedy and not self.config.noisy_net and float(self.rng.random()) < self.current_epsilon:
            return int(self.rng.choice(valid_indices))
        if not greedy and self.config.noisy_net:
            self.reset_noise()
        q_values = self.forward(encoded_obs, noisy=(not greedy and self.config.noisy_net))[0]
        masked_q = np.where(mask > 0.5, q_values, -np.inf)
        return int(np.argmax(masked_q))

    def act_encoded(
        self,
        observation: dict[str, Any],
        encoded_obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        greedy: bool = False,
    ) -> tuple[int, ActionRequest]:
        idx = self.select_action_index(encoded_obs, action_mask, greedy=greedy)
        return idx, resolve_discrete_action(observation, idx)

    def train_step(self, batch: TransitionBatch) -> tuple[dict[str, float], np.ndarray]:
        """Run one Double/Dueling TD update; returns (metrics_dict, abs_td_errors)."""
        x = batch.observations
        actions = batch.actions
        rewards = batch.rewards
        next_x = batch.next_observations
        terminated = batch.terminated.astype(np.float32)
        next_masks = batch.next_action_masks
        batch_size = x.shape[0]
        is_weights = (
            batch.weights.astype(np.float32)
            if isinstance(batch, PrioritizedTransitionBatch)
            else np.ones(batch_size, dtype=np.float32)
        )

        if self.config.noisy_net:
            self.reset_noise()
        pre_h, hidden, _, _, q_pred_all = self._forward_components(x, use_target=False, noisy=self.config.noisy_net)
        w_adv_eff, _ = self._effective_adv_weights(self.params, noisy=self.config.noisy_net)
        row_indices = np.arange(batch_size)
        q_pred = q_pred_all[row_indices, actions]

        # Target computation: Double DQN decouples action selection (online) from evaluation (target)
        next_q_target = self.forward(next_x, use_target=True)
        has_valid_next = np.any(next_masks > 0.5, axis=1)
        if self.config.double_dqn:
            next_q_online = self.forward(next_x, use_target=False)
            masked_online = np.where(next_masks > 0.5, next_q_online, -1e9)
            best_next_actions = np.argmax(masked_online, axis=1)
            next_boot = next_q_target[row_indices, best_next_actions]
        else:
            masked_target = np.where(next_masks > 0.5, next_q_target, -1e9)
            next_boot = np.max(masked_target, axis=1)
        next_boot = np.where(has_valid_next, next_boot, 0.0)
        targets = rewards + (1.0 - terminated) * self.config.discount * next_boot

        # Importance-sampled Huber loss
        td_error = q_pred - targets
        abs_err = np.abs(td_error)
        huber = np.where(abs_err <= 1.0, 0.5 * td_error * td_error, abs_err - 0.5)
        loss = float(np.mean(is_weights * huber))
        d_q_pred = (is_weights * np.clip(td_error, -1.0, 1.0)) / float(batch_size)

        # Backprop through Dueling (V + A - mean(A)) -> ReLU -> shared trunk
        d_q_all = np.zeros_like(q_pred_all, dtype=np.float32)
        d_q_all[row_indices, actions] = d_q_pred.astype(np.float32)

        if self.config.dueling:
            d_val = np.sum(d_q_all, axis=1, keepdims=True)  # (B, 1)
            d_adv = d_q_all - np.mean(d_q_all, axis=1, keepdims=True)  # (B, A)
            grad_w_val = hidden.T @ d_val
            grad_b_val = np.sum(d_val, axis=0)
            grad_w_adv = hidden.T @ d_adv
            grad_b_adv = np.sum(d_adv, axis=0)
            d_hidden = d_val @ self.params["w_val"].T + d_adv @ w_adv_eff.T
        else:
            grad_w_val = np.zeros_like(self.params["w_val"])
            grad_b_val = np.zeros_like(self.params["b_val"])
            grad_w_adv = hidden.T @ d_q_all
            grad_b_adv = np.sum(d_q_all, axis=0)
            d_hidden = d_q_all @ w_adv_eff.T

        d_pre_h = d_hidden * (pre_h > 0.0).astype(np.float32)
        grad_w1 = x.T @ d_pre_h
        grad_b1 = np.sum(d_pre_h, axis=0)

        grads = {
            "w1": grad_w1,
            "b1": grad_b1,
            "w_val": grad_w_val,
            "b_val": grad_b_val,
            "w_adv": grad_w_adv,
            "b_adv": grad_b_adv,
        }
        if self.config.noisy_net:
            grads["w_adv_sigma"] = grad_w_adv * self._eps_w
            grads["b_adv_sigma"] = grad_b_adv * self._eps_b
        if any(not np.all(np.isfinite(g)) for g in grads.values()):
            raise FloatingPointError("non-finite gradients detected in DuelingDQN backward pass")

        total_norm_sq = sum(float(np.sum(g * g)) for g in grads.values())
        grad_norm = float(np.sqrt(total_norm_sq))
        clip_coef = min(1.0, self.config.max_grad_norm / (grad_norm + 1e-12))

        self.optim_steps += 1
        t = self.optim_steps
        b1, b2, eps = self.config.adam_beta1, self.config.adam_beta2, self.config.adam_eps
        bc1 = 1.0 - b1**t
        bc2 = 1.0 - b2**t
        for name in self._param_names:
            g = (grads[name] * clip_coef).astype(np.float32)
            self.adam_m[name] = (b1 * self.adam_m[name] + (1.0 - b1) * g).astype(np.float32)
            self.adam_v[name] = (b2 * self.adam_v[name] + (1.0 - b2) * (g * g)).astype(np.float32)
            m_hat = self.adam_m[name] / bc1
            v_hat = self.adam_v[name] / bc2
            self.params[name] = (self.params[name] - self.config.learning_rate * m_hat / (np.sqrt(v_hat) + eps)).astype(
                np.float32
            )

        tau = self.config.target_update_tau
        for name in self._param_names:
            self.target_params[name] = ((1.0 - tau) * self.target_params[name] + tau * self.params[name]).astype(
                np.float32
            )

        if any(not np.all(np.isfinite(p)) for p in self.params.values()):
            raise FloatingPointError("non-finite parameters detected after DuelingDQN optimizer step")

        metrics = {
            "loss": loss,
            "grad_norm": grad_norm,
            "clipped_grad_norm": grad_norm * clip_coef,
            "mean_td_error": float(np.mean(abs_err)),
        }
        return metrics, abs_err.astype(np.float32)

    def save(self, path: Path) -> Path:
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
    def load(cls, path: Path) -> DuelingDQNPolicy:
        return cls.from_checkpoint(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_checkpoint(cls, payload: dict[str, Any]) -> DuelingDQNPolicy:
        if payload.get("version") != 1 or payload.get("algorithm") != cls.name:
            raise ValueError("unsupported Dueling DQN checkpoint")
        policy = cls(DuelingDQNConfig(**payload["config"]))
        policy.env_steps = int(payload["env_steps"])
        policy.optim_steps = int(payload["optim_steps"])
        if isinstance(payload.get("rng_state"), dict):
            policy.rng.bit_generator.state = payload["rng_state"]
        for name in policy._param_names:
            policy.params[name] = np.asarray(payload["params"][name], dtype=np.float32)
            policy.target_params[name] = np.asarray(payload["target_params"][name], dtype=np.float32)
            policy.adam_m[name] = np.asarray(payload["adam_m"][name], dtype=np.float32)
            policy.adam_v[name] = np.asarray(payload["adam_v"][name], dtype=np.float32)
        return policy


def train_dueling_dqn(
    environment_factory: Callable[[], Any],
    policy: DuelingDQNPolicy,
    seeds: list[int],
    *,
    encoder: ObservationEncoder | None = None,
    num_frames: int = 1,
    use_slam_memory: bool = False,
    slam_radius: int = 5,
    replay_capacity: int = 4096,
    batch_size: int = 32,
    warmup_steps: int = 32,
    max_steps: int = 128,
    reward_scale: float = 1.0,
    reward_clip: float | None = None,
    intrinsic_reward_coef: float = 0.0,
    n_step: int = 1,
    per_alpha: float = 0.6,
    per_beta_start: float = 0.4,
    per_beta_end: float = 1.0,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Train a DuelingDQNPolicy using PER, optional n-step returns, SLAM memory, and curiosity."""
    if not seeds or max_steps < 1:
        raise ValueError("training requires seeds and a positive max_steps")
    obs_encoder = encoder or ObservationEncoder(ObservationEncoderConfig())
    wrapped = EncodedEnvWrapper(
        environment_factory(),
        encoder=obs_encoder,
        num_frames=num_frames,
        reward_scale=reward_scale,
        reward_clip=reward_clip,
        use_slam_memory=use_slam_memory,
        slam_radius=slam_radius,
        intrinsic_reward_coef=intrinsic_reward_coef,
    )
    if policy.config.obs_dim != wrapped.observation_dim:
        wrapped.close()
        raise ValueError(f"policy obs_dim={policy.config.obs_dim} does not match encoded obs dim={wrapped.observation_dim}")

    buffer = PrioritizedReplayBuffer(
        capacity=replay_capacity,
        obs_dim=wrapped.observation_dim,
        num_actions=policy.config.num_actions,
        alpha=per_alpha,
        beta_start=per_beta_start,
        beta_end=per_beta_end,
    )
    accumulator = NStepTransitionAccumulator(buffer, n_step=n_step, discount=policy.config.discount)
    episodes: list[dict[str, Any]] = []
    losses: list[float] = []
    grad_norms: list[float] = []
    td_errors_hist: list[float] = []

    with wrapped as env:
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
                hit_limit = not terminated and not truncated and step == max_steps
                accumulator.add(
                    observation=encoded,
                    action=action_idx,
                    reward=reward,
                    next_observation=next_encoded,
                    terminated=terminated,
                    truncated=truncated or hit_limit,
                    next_action_mask=next_mask,
                )
                if policy.env_steps >= warmup_steps and buffer.is_ready(batch_size):
                    batch = buffer.sample(batch_size, policy.rng)
                    stats, td_err = policy.train_step(batch)
                    buffer.update_priorities(batch.indices, td_err)
                    losses.append(stats["loss"])
                    grad_norms.append(stats["grad_norm"])
                    td_errors_hist.append(stats["mean_td_error"])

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
        "mean_td_error": float(np.mean(td_errors_hist)) if td_errors_hist else 0.0,
        "replay_size": float(len(buffer)),
        "replay_memory_bytes": float(buffer.memory_bytes()),
    }
    return episodes, summary


def train_dueling_dqn_vec(
    environment_factory: Callable[[], Any],
    policy: DuelingDQNPolicy,
    *,
    num_envs: int = 4,
    total_env_steps: int = 512,
    seed_start: int = 0,
    encoder: ObservationEncoder | None = None,
    num_frames: int = 1,
    use_slam_memory: bool = True,
    slam_radius: int = 5,
    replay_capacity: int = 4096,
    batch_size: int = 32,
    warmup_steps: int = 32,
    reward_scale: float = 1.0,
    reward_clip: float | None = None,
    per_alpha: float = 0.6,
    per_beta_start: float = 0.4,
    per_beta_end: float = 1.0,
    n_step: int = 1,
    intrinsic_reward_coef: float = 0.0,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Vectorized Double/Dueling DQN trainer stepping N environments in parallel."""
    if num_envs < 1 or total_env_steps < 1:
        raise ValueError("num_envs and total_env_steps must be >= 1")
    obs_encoder = encoder or ObservationEncoder(ObservationEncoderConfig())

    def _make_wrapped() -> EncodedEnvWrapper:
        return EncodedEnvWrapper(
            environment_factory(),
            encoder=obs_encoder,
            num_frames=num_frames,
            reward_scale=reward_scale,
            reward_clip=reward_clip,
            use_slam_memory=use_slam_memory,
            slam_radius=slam_radius,
            intrinsic_reward_coef=intrinsic_reward_coef,
        )

    probe = _make_wrapped()
    obs_dim = probe.observation_dim
    probe.close()
    if policy.config.obs_dim != obs_dim:
        raise ValueError(f"policy obs_dim={policy.config.obs_dim} does not match encoded obs dim={obs_dim}")

    buffer = PrioritizedReplayBuffer(
        capacity=replay_capacity,
        obs_dim=obs_dim,
        num_actions=policy.config.num_actions,
        alpha=per_alpha,
        beta_start=per_beta_start,
        beta_end=per_beta_end,
    )
    accumulators = [
        NStepTransitionAccumulator(buffer, n_step=n_step, discount=policy.config.discount)
        for _ in range(num_envs)
    ]
    losses: list[float] = []
    completed_episodes = 0
    steps_done = 0

    with VecEmbodiedEnv(_make_wrapped, num_envs=num_envs, auto_reset=True) as vec:
        init_seeds = list(range(seed_start, seed_start + num_envs))
        init_opts = [reset_options_for_seed(s) for s in init_seeds] if reset_options_for_seed else None
        obs_list, infos = vec.reset_all(seeds=init_seeds, options_list=init_opts)
        encoded_batch, mask_batch = vec.stack_encoded(infos)

        while steps_done < total_env_steps:
            # Batched forward pass across all N envs
            if policy.config.noisy_net:
                policy.reset_noise()
            q_batch = policy.forward(encoded_batch, noisy=policy.config.noisy_net)
            action_indices: list[int] = []
            action_reqs: list[ActionRequest | dict[str, Any]] = []
            for i in range(num_envs):
                valid = np.flatnonzero(mask_batch[i] > 0.5)
                if valid.size == 0:
                    idx = 5
                elif not policy.config.noisy_net and float(policy.rng.random()) < policy.current_epsilon:
                    idx = int(policy.rng.choice(valid))
                else:
                    masked_q = np.where(mask_batch[i] > 0.5, q_batch[i], -np.inf)
                    idx = int(np.argmax(masked_q))
                action_indices.append(idx)
                action_reqs.append(resolve_discrete_action(obs_list[i], idx))

            next_obs_list, rewards, terminated, truncated, next_infos = vec.step_all(
                action_reqs, reset_options_for_seed=reset_options_for_seed
            )
            next_encoded_batch, next_mask_batch = vec.stack_encoded(next_infos)

            for i in range(num_envs):
                policy.env_steps += 1
                steps_done += 1
                done = bool(terminated[i] or truncated[i])
                if done:
                    completed_episodes += 1
                # On auto-reset, use final_info's encoded obs/mask for exact transition target
                term_info = next_infos[i].get("final_info") if done else None
                trans_next_obs = (
                    term_info["encoded_observation"]
                    if isinstance(term_info, dict) and "encoded_observation" in term_info
                    else next_encoded_batch[i]
                )
                trans_next_mask = (
                    term_info["action_mask"]
                    if isinstance(term_info, dict) and "action_mask" in term_info
                    else next_mask_batch[i]
                )
                accumulators[i].add(
                    observation=encoded_batch[i],
                    action=action_indices[i],
                    reward=float(rewards[i]),
                    next_observation=trans_next_obs,
                    terminated=bool(terminated[i]),
                    truncated=bool(truncated[i]),
                    next_action_mask=trans_next_mask,
                )

            if policy.env_steps >= warmup_steps and buffer.is_ready(batch_size):
                batch = buffer.sample(batch_size, policy.rng)
                stats, td_err = policy.train_step(batch)
                buffer.update_priorities(batch.indices, td_err)
                losses.append(stats["loss"])

            obs_list, encoded_batch, mask_batch = next_obs_list, next_encoded_batch, next_mask_batch

    return {
        "env_steps": float(policy.env_steps),
        "optim_steps": float(policy.optim_steps),
        "completed_episodes": float(completed_episodes),
        "mean_loss": float(np.mean(losses)) if losses else 0.0,
        "replay_size": float(len(buffer)),
    }
