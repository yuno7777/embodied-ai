"""Masked-Action Proximal Policy Optimization (PPO) with GAE-lambda (pure NumPy)."""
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
from .schemas import ActionRequest
from .vec_env import VecEmbodiedEnv


@dataclass(frozen=True)
class MaskedPPOConfig:
    """Configuration for on-policy Masked-Action PPO in float32 NumPy."""

    obs_dim: int
    num_actions: int = NUM_DISCRETE_ACTIONS
    hidden_dim: int = 64
    learning_rate: float = 3e-4
    discount: float = 0.95
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    rollout_steps: int = 128
    update_epochs: int = 4
    minibatch_size: int = 32
    normalize_advantages: bool = True
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.obs_dim < 1 or self.num_actions < 1 or self.hidden_dim < 1:
            raise ValueError("obs_dim, num_actions, and hidden_dim must be positive")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= self.discount <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("discount and gae_lambda must be in [0, 1]")
        if not 0 < self.clip_eps < 1:
            raise ValueError("clip_eps must be in (0, 1)")
        if self.value_coef < 0 or self.entropy_coef < 0:
            raise ValueError("value_coef and entropy_coef must be non-negative")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if self.rollout_steps < 1 or self.update_epochs < 1 or self.minibatch_size < 1:
            raise ValueError("rollout_steps, update_epochs, and minibatch_size must be >= 1")


class RolloutBuffer:
    """Fixed-size on-policy rollout buffer with exact terminated vs truncated GAE."""

    def __init__(self, capacity: int, obs_dim: int, num_actions: int) -> None:
        if capacity < 1 or obs_dim < 1 or num_actions < 1:
            raise ValueError("capacity, obs_dim, and num_actions must be >= 1")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.observations = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.action_masks = np.ones((capacity, num_actions), dtype=np.float32)
        self.log_probs = np.zeros(capacity, dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)
        self.truncated = np.zeros(capacity, dtype=np.bool_)
        self.advantages = np.zeros(capacity, dtype=np.float32)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def is_full(self) -> bool:
        return self._size >= self.capacity

    def reset(self) -> None:
        self._size = 0

    def add(
        self,
        observation: np.ndarray,
        action: int,
        action_mask: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        terminated: bool,
        truncated: bool,
    ) -> None:
        if self._size >= self.capacity:
            raise RuntimeError("RolloutBuffer is full; call reset() after update()")
        obs = np.asarray(observation, dtype=np.float32)
        mask = np.asarray(action_mask, dtype=np.float32)
        if obs.shape != (self.obs_dim,) or mask.shape != (self.num_actions,):
            raise ValueError("observation or action_mask shape mismatch")
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(mask)):
            raise ValueError("observation and action_mask must be finite")
        if not (np.isfinite(log_prob) and np.isfinite(reward) and np.isfinite(value)):
            raise ValueError("log_prob, reward, and value must be finite")
        idx = self._size
        self.observations[idx] = obs
        self.actions[idx] = int(action)
        self.action_masks[idx] = mask
        self.log_probs[idx] = float(log_prob)
        self.rewards[idx] = float(reward)
        self.values[idx] = float(value)
        self.terminated[idx] = bool(terminated)
        self.truncated[idx] = bool(truncated)
        self._size += 1

    def compute_returns_and_advantages(
        self,
        last_value: float,
        last_terminated: bool,
        *,
        discount: float,
        gae_lambda: float,
    ) -> None:
        """Compute GAE(lambda) advantages and TD(lambda) returns.

        True ``terminated`` states zero out bootstrapping, while ``truncated``
        episode boundaries reset the GAE trace without erasing value bootstrap.
        """
        n = self._size
        if n == 0:
            return
        gae = 0.0
        for t in range(n - 1, -1, -1):
            if t == n - 1:
                next_val = 0.0 if last_terminated else float(last_value)
                next_non_terminal = 0.0 if last_terminated else 1.0
                next_continue_trace = 0.0 if (self.terminated[t] or self.truncated[t]) else 1.0
            else:
                next_val = float(self.values[t + 1])
                next_non_terminal = 0.0 if self.terminated[t] else 1.0
                next_continue_trace = 0.0 if (self.terminated[t] or self.truncated[t]) else 1.0
            delta = float(self.rewards[t]) + discount * next_val * next_non_terminal - float(self.values[t])
            gae = delta + discount * gae_lambda * next_continue_trace * gae
            self.advantages[t] = float(gae)
            self.returns[t] = float(gae + self.values[t])


class MaskedPPOPolicy:
    """Action-masked Actor-Critic PPO policy in float32 NumPy.

    Invalid action slots receive zero probability mass via logit masking before
    softmax. Supports deterministic greedy evaluation and full checkpointing.
    """

    name = "masked_ppo"
    _PARAM_NAMES = ("w1", "b1", "w_pi", "b_pi", "w_v", "b_v")

    def __init__(self, config: MaskedPPOConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.env_steps: int = 0
        self.optim_steps: int = 0

        scale1 = np.float32(np.sqrt(1.0 / config.obs_dim))
        scale_pi = np.float32(0.01 / np.sqrt(config.hidden_dim))
        scale_v = np.float32(1.0 / np.sqrt(config.hidden_dim))
        self.params: dict[str, np.ndarray] = {
            "w1": (self.rng.standard_normal((config.obs_dim, config.hidden_dim)) * scale1).astype(np.float32),
            "b1": np.zeros(config.hidden_dim, dtype=np.float32),
            "w_pi": (self.rng.standard_normal((config.hidden_dim, config.num_actions)) * scale_pi).astype(np.float32),
            "b_pi": np.zeros(config.num_actions, dtype=np.float32),
            "w_v": (self.rng.standard_normal((config.hidden_dim, 1)) * scale_v).astype(np.float32),
            "b_v": np.zeros(1, dtype=np.float32),
        }
        self.adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    @staticmethod
    def masked_probs_and_log_probs(logits: np.ndarray, action_masks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute masked probabilities, masked log-probs, and per-row entropy."""
        mask = (np.asarray(action_masks, dtype=np.float32) > 0.5).astype(np.float32)
        # Ensure at least one valid slot per row to prevent NaN softmax
        empty_rows = np.sum(mask, axis=1) < 0.5
        if np.any(empty_rows):
            mask[empty_rows, 5] = 1.0
        masked_logits = np.where(mask > 0.5, logits, np.float32(-1e9))
        row_max = np.max(masked_logits, axis=1, keepdims=True)
        shifted = masked_logits - row_max
        exp_valid = np.where(mask > 0.5, np.exp(shifted), np.float32(0.0))
        sum_exp = np.sum(exp_valid, axis=1, keepdims=True)
        log_z = np.log(np.maximum(sum_exp, np.float32(1e-12)))
        probs = exp_valid / np.maximum(sum_exp, np.float32(1e-12))
        log_probs = np.where(mask > 0.5, shifted - log_z, np.float32(0.0))
        entropy = -np.sum(probs * log_probs, axis=1)
        return probs.astype(np.float32), log_probs.astype(np.float32), entropy.astype(np.float32)

    def forward(self, obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (hidden, logits, values) for input shape (B, obs_dim)."""
        x = np.asarray(obs_batch, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.config.obs_dim:
            raise ValueError(f"expected input shape (B, {self.config.obs_dim}), got {x.shape}")
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"]).astype(np.float32)
        logits = (hidden @ self.params["w_pi"] + self.params["b_pi"]).astype(np.float32)
        values = (hidden @ self.params["w_v"] + self.params["b_v"]).reshape(-1).astype(np.float32)
        if not (np.all(np.isfinite(logits)) and np.all(np.isfinite(values))):
            raise FloatingPointError("non-finite outputs detected in MaskedPPO forward pass")
        return hidden, logits, values

    def value(self, encoded_obs: np.ndarray) -> float:
        _, _, values = self.forward(encoded_obs)
        return float(values[0])

    def act_encoded(
        self,
        observation: dict[str, Any],
        encoded_obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        greedy: bool = False,
    ) -> tuple[int, ActionRequest, float, float]:
        """Sample (or greedily select) a valid discrete action with log_prob and value."""
        _, logits, values = self.forward(encoded_obs)
        mask_2d = np.asarray(action_mask, dtype=np.float32)[None, :]
        probs, log_probs, _ = self.masked_probs_and_log_probs(logits, mask_2d)
        p = probs[0].astype(np.float64)
        p = p / np.sum(p)
        if greedy:
            masked_logits = np.where(mask_2d[0] > 0.5, logits[0], -np.inf)
            action_idx = int(np.argmax(masked_logits))
        else:
            action_idx = int(self.rng.choice(self.config.num_actions, p=p))
        return action_idx, resolve_discrete_action(observation, action_idx), float(log_probs[0, action_idx]), float(values[0])

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        """Run multi-epoch clipped PPO minibatch updates over a filled RolloutBuffer."""
        n = len(buffer)
        if n == 0:
            raise ValueError("cannot update MaskedPPOPolicy from an empty RolloutBuffer")

        obs_all = buffer.observations[:n]
        act_all = buffer.actions[:n]
        mask_all = buffer.action_masks[:n]
        old_logp_all = buffer.log_probs[:n]
        ret_all = buffer.returns[:n]
        adv_all = buffer.advantages[:n].copy()
        if self.config.normalize_advantages and n > 1:
            std = float(np.std(adv_all))
            adv_all = (adv_all - float(np.mean(adv_all))) / (std + 1e-8)

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []
        grad_norms: list[float] = []

        mb_size = min(self.config.minibatch_size, n)
        for _ in range(self.config.update_epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, mb_size):
                idx = perm[start : start + mb_size]
                if idx.size == 0:
                    continue
                x = obs_all[idx]
                actions = act_all[idx]
                masks = mask_all[idx]
                old_logp = old_logp_all[idx]
                returns = ret_all[idx]
                advantages = adv_all[idx]
                bsz = x.shape[0]
                rows = np.arange(bsz)

                hidden, logits, values = self.forward(x)
                probs, log_probs, entropy = self.masked_probs_and_log_probs(logits, masks)
                new_logp = log_probs[rows, actions]
                log_ratio = np.clip(new_logp - old_logp, -20.0, 20.0)
                ratio = np.exp(log_ratio).astype(np.float32)

                # Clipped surrogate objective
                surr1 = ratio * advantages
                clipped_ratio = np.clip(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps)
                surr2 = clipped_ratio * advantages
                policy_loss = float(-np.mean(np.minimum(surr1, surr2)))

                # Value loss & entropy bonus
                val_err = values - returns
                value_loss = float(0.5 * np.mean(val_err * val_err))
                mean_entropy = float(np.mean(entropy))

                # Analytical gradients w.r.t. logits and values
                active = (surr1 <= surr2).astype(np.float32)
                g_logp = (-ratio * advantages * active) / float(bsz)
                one_hot = np.zeros_like(probs, dtype=np.float32)
                one_hot[rows, actions] = 1.0
                valid_mask = (masks > 0.5).astype(np.float32)
                d_logits_pi = (g_logp[:, None] * (one_hot - probs)) * valid_mask
                d_logits_ent = (
                    (self.config.entropy_coef / float(bsz))
                    * probs
                    * (log_probs + entropy[:, None])
                    * valid_mask
                )
                d_logits = (d_logits_pi + d_logits_ent).astype(np.float32)
                d_values = ((self.config.value_coef / float(bsz)) * val_err).reshape(-1, 1).astype(np.float32)

                grad_w_pi = hidden.T @ d_logits
                grad_b_pi = np.sum(d_logits, axis=0)
                grad_w_v = hidden.T @ d_values
                grad_b_v = np.sum(d_values, axis=0)
                d_hidden = d_logits @ self.params["w_pi"].T + d_values @ self.params["w_v"].T
                d_pre_h = d_hidden * (1.0 - hidden * hidden)
                grad_w1 = x.T @ d_pre_h
                grad_b1 = np.sum(d_pre_h, axis=0)

                grads = {
                    "w1": grad_w1,
                    "b1": grad_b1,
                    "w_pi": grad_w_pi,
                    "b_pi": grad_b_pi,
                    "w_v": grad_w_v,
                    "b_v": grad_b_v,
                }
                if any(not np.all(np.isfinite(g)) for g in grads.values()):
                    raise FloatingPointError("non-finite gradients detected in MaskedPPO backward pass")

                total_norm_sq = sum(float(np.sum(g * g)) for g in grads.values())
                grad_norm = float(np.sqrt(total_norm_sq))
                clip_coef = min(1.0, self.config.max_grad_norm / (grad_norm + 1e-12))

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
                    self.params[name] = (
                        self.params[name] - self.config.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
                    ).astype(np.float32)

                if any(not np.all(np.isfinite(p)) for p in self.params.values()):
                    raise FloatingPointError("non-finite parameters detected after MaskedPPO optimizer step")

                policy_losses.append(policy_loss)
                value_losses.append(value_loss)
                entropies.append(mean_entropy)
                approx_kls.append(float(np.mean((ratio - 1.0) - log_ratio)))
                clip_fracs.append(float(np.mean(np.abs(ratio - 1.0) > self.config.clip_eps)))
                grad_norms.append(grad_norm)

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "approx_kl": float(np.mean(approx_kls)),
            "clip_fraction": float(np.mean(clip_fracs)),
            "grad_norm": float(np.mean(grad_norms)),
        }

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
            "adam_m": {k: v.tolist() for k, v in self.adam_m.items()},
            "adam_v": {k: v.tolist() for k, v in self.adam_v.items()},
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> MaskedPPOPolicy:
        return cls.from_checkpoint(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_checkpoint(cls, payload: dict[str, Any]) -> MaskedPPOPolicy:
        if payload.get("version") != 1 or payload.get("algorithm") != cls.name:
            raise ValueError("unsupported Masked PPO checkpoint")
        policy = cls(MaskedPPOConfig(**payload["config"]))
        policy.env_steps = int(payload["env_steps"])
        policy.optim_steps = int(payload["optim_steps"])
        if isinstance(payload.get("rng_state"), dict):
            policy.rng.bit_generator.state = payload["rng_state"]
        for name in cls._PARAM_NAMES:
            policy.params[name] = np.asarray(payload["params"][name], dtype=np.float32)
            policy.adam_m[name] = np.asarray(payload["adam_m"][name], dtype=np.float32)
            policy.adam_v[name] = np.asarray(payload["adam_v"][name], dtype=np.float32)
        return policy


def train_masked_ppo(
    environment_factory: Callable[[], Any],
    policy: MaskedPPOPolicy,
    seeds: list[int],
    *,
    encoder: ObservationEncoder | None = None,
    num_frames: int = 1,
    use_slam_memory: bool = False,
    slam_radius: int = 5,
    max_steps: int = 128,
    reward_scale: float = 1.0,
    reward_clip: float | None = None,
    intrinsic_reward_coef: float = 0.0,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Train a MaskedPPOPolicy over explicit episode seeds with fixed-length rollouts."""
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

    buffer = RolloutBuffer(
        capacity=policy.config.rollout_steps,
        obs_dim=wrapped.observation_dim,
        num_actions=policy.config.num_actions,
    )
    episodes: list[dict[str, Any]] = []
    update_history: list[dict[str, float]] = []

    def _flush_buffer(last_obs_encoded: np.ndarray, last_terminated: bool) -> None:
        if len(buffer) == 0:
            return
        last_val = 0.0 if last_terminated else policy.value(last_obs_encoded)
        buffer.compute_returns_and_advantages(
            last_val,
            last_terminated,
            discount=policy.config.discount,
            gae_lambda=policy.config.gae_lambda,
        )
        update_history.append(policy.update(buffer))
        buffer.reset()

    with wrapped as env:
        for seed in seeds:
            options = reset_options_for_seed(seed) if reset_options_for_seed else None
            observation, reset_info = env.reset(seed=seed, options=options)
            encoded = reset_info["encoded_observation"]
            action_mask = reset_info["action_mask"]
            total_reward = 0.0
            last_info: dict[str, Any] = {}
            last_terminated = False
            started = time.perf_counter()

            for step in range(1, max_steps + 1):
                action_idx, action_req, log_prob, val = policy.act_encoded(
                    observation, encoded, action_mask, greedy=False
                )
                policy.env_steps += 1
                next_obs, reward, terminated, truncated, info = env.step(action_req)
                next_encoded = info["encoded_observation"]
                next_mask = info["action_mask"]
                hit_trainer_limit = (not terminated and not truncated and step == max_steps)

                buffer.add(
                    observation=encoded,
                    action=action_idx,
                    action_mask=action_mask,
                    log_prob=log_prob,
                    reward=reward,
                    value=val,
                    terminated=terminated,
                    truncated=truncated or hit_trainer_limit,
                )
                last_info = info
                last_terminated = terminated
                observation, encoded, action_mask = next_obs, next_encoded, next_mask
                total_reward += float(info.get("raw_reward", reward))

                if buffer.is_full:
                    _flush_buffer(encoded, last_terminated)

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

        if len(buffer) > 0:
            _flush_buffer(encoded, last_terminated)

    summary = {
        "env_steps": float(policy.env_steps),
        "optim_steps": float(policy.optim_steps),
        "updates": float(len(update_history)),
        "mean_policy_loss": float(np.mean([u["policy_loss"] for u in update_history])) if update_history else 0.0,
        "mean_value_loss": float(np.mean([u["value_loss"] for u in update_history])) if update_history else 0.0,
        "mean_entropy": float(np.mean([u["entropy"] for u in update_history])) if update_history else 0.0,
        "mean_approx_kl": float(np.mean([u["approx_kl"] for u in update_history])) if update_history else 0.0,
        "mean_clip_fraction": float(np.mean([u["clip_fraction"] for u in update_history])) if update_history else 0.0,
    }
    return episodes, summary


def train_masked_ppo_vec(
    environment_factory: Callable[[], Any],
    policy: MaskedPPOPolicy,
    *,
    num_envs: int = 4,
    total_env_steps: int = 512,
    seed_start: int = 0,
    encoder: ObservationEncoder | None = None,
    num_frames: int = 1,
    use_slam_memory: bool = True,
    slam_radius: int = 5,
    reward_scale: float = 1.0,
    reward_clip: float | None = None,
    intrinsic_reward_coef: float = 0.0,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Vectorized Masked-Action PPO trainer collecting parallel rollouts across N envs."""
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

    per_env_horizon = max(1, policy.config.rollout_steps // num_envs)
    buffers = [RolloutBuffer(per_env_horizon, obs_dim, policy.config.num_actions) for _ in range(num_envs)]
    merged = RolloutBuffer(per_env_horizon * num_envs, obs_dim, policy.config.num_actions)
    update_history: list[dict[str, float]] = []
    completed_episodes = 0
    steps_done = 0

    with VecEmbodiedEnv(_make_wrapped, num_envs=num_envs, auto_reset=True) as vec:
        init_seeds = list(range(seed_start, seed_start + num_envs))
        init_opts = [reset_options_for_seed(s) for s in init_seeds] if reset_options_for_seed else None
        obs_list, infos = vec.reset_all(seeds=init_seeds, options_list=init_opts)
        encoded_batch, mask_batch = vec.stack_encoded(infos)

        while steps_done < total_env_steps:
            for buf in buffers:
                buf.reset()
            last_term = np.zeros(num_envs, dtype=np.bool_)

            for _ in range(per_env_horizon):
                _, logits, values = policy.forward(encoded_batch)
                probs, log_probs, _ = policy.masked_probs_and_log_probs(logits, mask_batch)
                act_indices: list[int] = []
                act_reqs: list[ActionRequest | dict[str, Any]] = []
                for i in range(num_envs):
                    p = probs[i].astype(np.float64)
                    p = p / np.sum(p)
                    idx = int(policy.rng.choice(policy.config.num_actions, p=p))
                    act_indices.append(idx)
                    act_reqs.append(resolve_discrete_action(obs_list[i], idx))

                next_obs_list, rewards, terminated, truncated, next_infos = vec.step_all(
                    act_reqs, reset_options_for_seed=reset_options_for_seed
                )
                next_encoded_batch, next_mask_batch = vec.stack_encoded(next_infos)

                for i in range(num_envs):
                    policy.env_steps += 1
                    steps_done += 1
                    if terminated[i] or truncated[i]:
                        completed_episodes += 1
                    buffers[i].add(
                        observation=encoded_batch[i],
                        action=act_indices[i],
                        action_mask=mask_batch[i],
                        log_prob=float(log_probs[i, act_indices[i]]),
                        reward=float(rewards[i]),
                        value=float(values[i]),
                        terminated=bool(terminated[i]),
                        truncated=bool(truncated[i]),
                    )
                last_term = terminated
                obs_list, encoded_batch, mask_batch = next_obs_list, next_encoded_batch, next_mask_batch
                if steps_done >= total_env_steps:
                    break

            _, _, last_values = policy.forward(encoded_batch)
            merged.reset()
            cursor = 0
            for i in range(num_envs):
                n_i = len(buffers[i])
                if n_i == 0:
                    continue
                buffers[i].compute_returns_and_advantages(
                    0.0 if last_term[i] else float(last_values[i]),
                    bool(last_term[i]),
                    discount=policy.config.discount,
                    gae_lambda=policy.config.gae_lambda,
                )
                merged.observations[cursor : cursor + n_i] = buffers[i].observations[:n_i]
                merged.actions[cursor : cursor + n_i] = buffers[i].actions[:n_i]
                merged.action_masks[cursor : cursor + n_i] = buffers[i].action_masks[:n_i]
                merged.log_probs[cursor : cursor + n_i] = buffers[i].log_probs[:n_i]
                merged.rewards[cursor : cursor + n_i] = buffers[i].rewards[:n_i]
                merged.values[cursor : cursor + n_i] = buffers[i].values[:n_i]
                merged.advantages[cursor : cursor + n_i] = buffers[i].advantages[:n_i]
                merged.returns[cursor : cursor + n_i] = buffers[i].returns[:n_i]
                cursor += n_i
            merged._size = cursor
            if len(merged) > 0:
                update_history.append(policy.update(merged))

    return {
        "env_steps": float(policy.env_steps),
        "optim_steps": float(policy.optim_steps),
        "updates": float(len(update_history)),
        "completed_episodes": float(completed_episodes),
        "mean_policy_loss": float(np.mean([u["policy_loss"] for u in update_history])) if update_history else 0.0,
        "mean_value_loss": float(np.mean([u["value_loss"] for u in update_history])) if update_history else 0.0,
        "mean_entropy": float(np.mean([u["entropy"] for u in update_history])) if update_history else 0.0,
    }
