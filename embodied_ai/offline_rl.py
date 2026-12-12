"""Offline Behavior Cloning (BC) trained directly on exported trajectory datasets."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .datasets import world_model_transitions
from .observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    ObservationEncoder,
    ObservationEncoderConfig,
    action_to_discrete_index,
    discrete_action_mask,
    resolve_discrete_action,
)
from .ppo import MaskedPPOPolicy
from .schemas import ActionRequest


@dataclass(frozen=True)
class BehaviorCloningConfig:
    """Configuration for masked cross-entropy Behavior Cloning in float32 NumPy."""

    obs_dim: int
    num_actions: int = NUM_DISCRETE_ACTIONS
    hidden_dim: int = 64
    learning_rate: float = 1e-3
    max_grad_norm: float = 1.0
    epochs: int = 10
    batch_size: int = 32
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.obs_dim < 1 or self.num_actions < 1 or self.hidden_dim < 1:
            raise ValueError("obs_dim, num_actions, and hidden_dim must be positive")
        if not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if self.max_grad_norm <= 0 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("max_grad_norm, epochs, and batch_size must be positive")


class BehaviorCloningPolicy:
    """Offline imitation policy trained via action-masked cross-entropy on trajectory logs."""

    name = "behavior_cloning"
    _PARAM_NAMES = ("w1", "b1", "w2", "b2")

    def __init__(self, config: BehaviorCloningConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.optim_steps: int = 0
        s1 = np.float32(np.sqrt(2.0 / config.obs_dim))
        s2 = np.float32(np.sqrt(1.0 / config.hidden_dim))
        self.params: dict[str, np.ndarray] = {
            "w1": (self.rng.standard_normal((config.obs_dim, config.hidden_dim)) * s1).astype(np.float32),
            "b1": np.zeros(config.hidden_dim, dtype=np.float32),
            "w2": (self.rng.standard_normal((config.hidden_dim, config.num_actions)) * s2).astype(np.float32),
            "b2": np.zeros(config.num_actions, dtype=np.float32),
        }
        self.adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(obs_batch, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.config.obs_dim:
            raise ValueError(f"expected input shape (B, {self.config.obs_dim}), got {x.shape}")
        pre_h = (x @ self.params["w1"] + self.params["b1"]).astype(np.float32)
        hidden = np.maximum(0.0, pre_h).astype(np.float32)
        logits = (hidden @ self.params["w2"] + self.params["b2"]).astype(np.float32)
        if not np.all(np.isfinite(logits)):
            raise FloatingPointError("non-finite logits in BehaviorCloning forward pass")
        return pre_h, hidden, logits

    def act_encoded(
        self,
        observation: dict[str, Any],
        encoded_obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        greedy: bool = True,
    ) -> tuple[int, ActionRequest]:
        _, _, logits = self.forward(encoded_obs)
        mask_2d = np.asarray(action_mask, dtype=np.float32)[None, :]
        probs, _, _ = MaskedPPOPolicy.masked_probs_and_log_probs(logits, mask_2d)
        if greedy:
            masked_logits = np.where(mask_2d[0] > 0.5, logits[0], -np.inf)
            idx = int(np.argmax(masked_logits))
        else:
            p = probs[0].astype(np.float64)
            p = p / np.sum(p)
            idx = int(self.rng.choice(self.config.num_actions, p=p))
        return idx, resolve_discrete_action(observation, idx)

    def fit_arrays(self, obs: np.ndarray, actions: np.ndarray, masks: np.ndarray) -> dict[str, float]:
        """Train on pre-encoded arrays (N, obs_dim), (N,), (N, num_actions)."""
        n = obs.shape[0]
        if n == 0:
            raise ValueError("behavior cloning dataset is empty")
        losses: list[float] = []
        accs: list[float] = []
        mb = min(self.config.batch_size, n)

        for _ in range(self.config.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                x = obs[idx]
                y = actions[idx]
                m = masks[idx]
                bsz = x.shape[0]
                rows = np.arange(bsz)

                pre_h, hidden, logits = self.forward(x)
                probs, log_probs, _ = MaskedPPOPolicy.masked_probs_and_log_probs(logits, m)
                loss = float(-np.mean(log_probs[rows, y]))
                preds = np.argmax(np.where(m > 0.5, logits, -np.inf), axis=1)
                acc = float(np.mean(preds == y))

                d_logits = probs.copy()
                d_logits[rows, y] -= 1.0
                d_logits = (d_logits * (m > 0.5).astype(np.float32)) / float(bsz)
                grad_w2 = hidden.T @ d_logits
                grad_b2 = np.sum(d_logits, axis=0)
                d_hidden = d_logits @ self.params["w2"].T
                d_pre_h = d_hidden * (pre_h > 0.0).astype(np.float32)
                grad_w1 = x.T @ d_pre_h
                grad_b1 = np.sum(d_pre_h, axis=0)

                grads = {"w1": grad_w1, "b1": grad_b1, "w2": grad_w2, "b2": grad_b2}
                total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
                clip_coef = min(1.0, self.config.max_grad_norm / (total_norm + 1e-12))

                self.optim_steps += 1
                t = self.optim_steps
                b1, b2, eps = self.config.adam_beta1, self.config.adam_beta2, self.config.adam_eps
                bc1, bc2 = 1.0 - b1**t, 1.0 - b2**t
                for name in self._PARAM_NAMES:
                    g = (grads[name] * clip_coef).astype(np.float32)
                    self.adam_m[name] = (b1 * self.adam_m[name] + (1.0 - b1) * g).astype(np.float32)
                    self.adam_v[name] = (b2 * self.adam_v[name] + (1.0 - b2) * (g * g)).astype(np.float32)
                    self.params[name] = (
                        self.params[name]
                        - self.config.learning_rate * (self.adam_m[name] / bc1) / (np.sqrt(self.adam_v[name] / bc2) + eps)
                    ).astype(np.float32)
                losses.append(loss)
                accs.append(acc)

        return {
            "samples": float(n),
            "optim_steps": float(self.optim_steps),
            "final_loss": losses[-1],
            "mean_loss": float(np.mean(losses)),
            "final_accuracy": accs[-1],
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "algorithm": self.name,
            "config": asdict(self.config),
            "optim_steps": self.optim_steps,
            "params": {k: v.tolist() for k, v in self.params.items()},
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> BehaviorCloningPolicy:
        return cls.from_checkpoint(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_checkpoint(cls, payload: dict[str, Any]) -> BehaviorCloningPolicy:
        if payload.get("version") != 1 or payload.get("algorithm") != cls.name:
            raise ValueError("unsupported Behavior Cloning checkpoint")
        policy = cls(BehaviorCloningConfig(**payload["config"]))
        policy.optim_steps = int(payload.get("optim_steps", 0))
        for name in cls._PARAM_NAMES:
            policy.params[name] = np.asarray(payload["params"][name], dtype=np.float32)
        return policy


def train_behavior_cloning(
    records: list[dict[str, Any]],
    *,
    encoder: ObservationEncoder | None = None,
    hidden_dim: int = 64,
    learning_rate: float = 1e-3,
    epochs: int = 10,
    batch_size: int = 32,
    seed: int = 0,
) -> tuple[BehaviorCloningPolicy, dict[str, float]]:
    """Build (obs, action, mask) pairs from exported trajectories and fit BehaviorCloningPolicy."""
    obs_encoder = encoder or ObservationEncoder(ObservationEncoderConfig())
    transitions = world_model_transitions(records)
    obs_list: list[np.ndarray] = []
    act_list: list[int] = []
    mask_list: list[np.ndarray] = []

    for row in transitions:
        raw_obs = row.get("observation_t")
        raw_act = row.get("action_t")
        if not isinstance(raw_obs, dict) or not isinstance(raw_act, dict):
            continue
        try:
            req = ActionRequest.model_validate(raw_act)
            act_idx = action_to_discrete_index(req)
        except ValueError:
            continue
        mask = discrete_action_mask(raw_obs)
        mask[act_idx] = 1.0  # ensure demonstrated action is valid in supervision mask
        obs_list.append(obs_encoder.encode(raw_obs))
        act_list.append(act_idx)
        mask_list.append(mask)

    if not obs_list:
        raise ValueError("no trainable discrete transitions found in supplied trajectory records")

    policy = BehaviorCloningPolicy(
        BehaviorCloningConfig(
            obs_dim=obs_encoder.feature_dim,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
        ),
        seed=seed,
    )
    stats = policy.fit_arrays(
        np.stack(obs_list, axis=0).astype(np.float32),
        np.array(act_list, dtype=np.int64),
        np.stack(mask_list, axis=0).astype(np.float32),
    )
    return policy, stats


@dataclass(frozen=True)
class IQLConfig:
    """Configuration for offline Implicit Q-Learning (IQL) in float32 NumPy."""

    obs_dim: int
    num_actions: int = NUM_DISCRETE_ACTIONS
    hidden_dim: int = 64
    learning_rate: float = 1e-3
    discount: float = 0.95
    expectile_tau: float = 0.7
    temperature_beta: float = 3.0
    max_weight: float = 20.0
    max_grad_norm: float = 1.0
    epochs: int = 10
    batch_size: int = 32

    def __post_init__(self) -> None:
        if self.obs_dim < 1 or self.num_actions < 1 or self.hidden_dim < 1:
            raise ValueError("obs_dim, num_actions, and hidden_dim must be positive")
        if not 0.5 < self.expectile_tau < 1.0:
            raise ValueError("expectile_tau must be in (0.5, 1.0)")
        if self.temperature_beta <= 0 or self.max_weight <= 0 or self.max_grad_norm <= 0:
            raise ValueError("temperature_beta, max_weight, and max_grad_norm must be positive")


class IQLPolicy:
    """Offline Implicit Q-Learning (expectile V + TD Q + Advantage-Weighted actor)."""

    name = "iql"
    _PARAM_NAMES = ("w1", "b1", "w_v", "b_v", "w_q", "b_q", "w_pi", "b_pi")

    def __init__(self, config: IQLConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.optim_steps = 0
        s1 = np.float32(np.sqrt(2.0 / config.obs_dim))
        sh = np.float32(np.sqrt(1.0 / config.hidden_dim))
        self.params: dict[str, np.ndarray] = {
            "w1": (self.rng.standard_normal((config.obs_dim, config.hidden_dim)) * s1).astype(np.float32),
            "b1": np.zeros(config.hidden_dim, dtype=np.float32),
            "w_v": (self.rng.standard_normal((config.hidden_dim, 1)) * sh).astype(np.float32),
            "b_v": np.zeros(1, dtype=np.float32),
            "w_q": (self.rng.standard_normal((config.hidden_dim, config.num_actions)) * sh).astype(np.float32),
            "b_q": np.zeros(config.num_actions, dtype=np.float32),
            "w_pi": (self.rng.standard_normal((config.hidden_dim, config.num_actions)) * (sh * 0.1)).astype(np.float32),
            "b_pi": np.zeros(config.num_actions, dtype=np.float32),
        }
        self.adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}

    def forward(self, obs_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(obs_batch, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.config.obs_dim:
            raise ValueError(f"expected input shape (B, {self.config.obs_dim}), got {x.shape}")
        pre_h = (x @ self.params["w1"] + self.params["b1"]).astype(np.float32)
        hidden = np.maximum(0.0, pre_h).astype(np.float32)
        values = (hidden @ self.params["w_v"] + self.params["b_v"]).reshape(-1).astype(np.float32)
        q_vals = (hidden @ self.params["w_q"] + self.params["b_q"]).astype(np.float32)
        logits = (hidden @ self.params["w_pi"] + self.params["b_pi"]).astype(np.float32)
        if not (np.all(np.isfinite(values)) and np.all(np.isfinite(q_vals)) and np.all(np.isfinite(logits))):
            raise FloatingPointError("non-finite outputs in IQL forward pass")
        return pre_h, hidden, values, q_vals, logits

    def act_encoded(
        self,
        observation: dict[str, Any],
        encoded_obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        greedy: bool = True,
    ) -> tuple[int, ActionRequest]:
        _, _, _, _, logits = self.forward(encoded_obs)
        mask_2d = np.asarray(action_mask, dtype=np.float32)[None, :]
        probs, _, _ = MaskedPPOPolicy.masked_probs_and_log_probs(logits, mask_2d)
        if greedy:
            idx = int(np.argmax(np.where(mask_2d[0] > 0.5, logits[0], -np.inf)))
        else:
            p = probs[0].astype(np.float64)
            idx = int(self.rng.choice(self.config.num_actions, p=p / np.sum(p)))
        return idx, resolve_discrete_action(observation, idx)

    def fit_transitions(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        terminated: np.ndarray,
        masks: np.ndarray,
    ) -> dict[str, float]:
        n = obs.shape[0]
        if n == 0:
            raise ValueError("IQL dataset is empty")
        v_losses: list[float] = []
        q_losses: list[float] = []
        pi_losses: list[float] = []
        mb = min(self.config.batch_size, n)

        for _ in range(self.config.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                x, a, r, nx, term, m = (
                    obs[idx],
                    actions[idx],
                    rewards[idx],
                    next_obs[idx],
                    terminated[idx].astype(np.float32),
                    masks[idx],
                )
                bsz = x.shape[0]
                rows = np.arange(bsz)

                pre_h, hidden, v_pred, q_all, logits = self.forward(x)
                _, _, next_v, _, _ = self.forward(nx)
                q_sa = q_all[rows, a]

                # 1) Expectile value loss w.r.t. stop-grad q_sa
                diff_v = q_sa - v_pred
                expectile_w = np.where(diff_v < 0.0, 1.0 - self.config.expectile_tau, self.config.expectile_tau).astype(
                    np.float32
                )
                v_loss = float(np.mean(expectile_w * (diff_v**2)))
                d_v = (-2.0 * expectile_w * diff_v / float(bsz)).reshape(-1, 1).astype(np.float32)

                # 2) Q-value TD loss toward r + gamma * (1 - term) * V(s')
                q_target = r + (1.0 - term) * self.config.discount * next_v
                diff_q = q_sa - q_target
                q_loss = float(0.5 * np.mean(diff_q**2))
                d_q_all = np.zeros_like(q_all, dtype=np.float32)
                d_q_all[rows, a] = (diff_q / float(bsz)).astype(np.float32)

                # 3) Advantage-Weighted Regression (AWR) actor loss
                adv = q_sa - v_pred
                awr_w = np.minimum(
                    self.config.max_weight,
                    np.exp(np.clip(self.config.temperature_beta * adv, -10.0, 10.0)),
                ).astype(np.float32)
                probs, log_probs, _ = MaskedPPOPolicy.masked_probs_and_log_probs(logits, m)
                pi_loss = float(-np.mean(awr_w * log_probs[rows, a]))
                d_logits = probs.copy()
                d_logits[rows, a] -= 1.0
                d_logits = ((awr_w[:, None] * d_logits) * (m > 0.5).astype(np.float32)) / float(bsz)

                grad_w_v = hidden.T @ d_v
                grad_b_v = np.sum(d_v, axis=0)
                grad_w_q = hidden.T @ d_q_all
                grad_b_q = np.sum(d_q_all, axis=0)
                grad_w_pi = hidden.T @ d_logits
                grad_b_pi = np.sum(d_logits, axis=0)
                d_hidden = (
                    d_v @ self.params["w_v"].T + d_q_all @ self.params["w_q"].T + d_logits @ self.params["w_pi"].T
                )
                d_pre_h = d_hidden * (pre_h > 0.0).astype(np.float32)
                grad_w1 = x.T @ d_pre_h
                grad_b1 = np.sum(d_pre_h, axis=0)

                grads = {
                    "w1": grad_w1,
                    "b1": grad_b1,
                    "w_v": grad_w_v,
                    "b_v": grad_b_v,
                    "w_q": grad_w_q,
                    "b_q": grad_b_q,
                    "w_pi": grad_w_pi,
                    "b_pi": grad_b_pi,
                }
                total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
                clip_coef = min(1.0, self.config.max_grad_norm / (total_norm + 1e-12))

                self.optim_steps += 1
                t = self.optim_steps
                bc1, bc2 = 1.0 - 0.9**t, 1.0 - 0.999**t
                for name in self._PARAM_NAMES:
                    g = (grads[name] * clip_coef).astype(np.float32)
                    self.adam_m[name] = (0.9 * self.adam_m[name] + 0.1 * g).astype(np.float32)
                    self.adam_v[name] = (0.999 * self.adam_v[name] + 0.001 * (g * g)).astype(np.float32)
                    self.params[name] = (
                        self.params[name]
                        - self.config.learning_rate * (self.adam_m[name] / bc1) / (np.sqrt(self.adam_v[name] / bc2) + 1e-8)
                    ).astype(np.float32)

                v_losses.append(v_loss)
                q_losses.append(q_loss)
                pi_losses.append(pi_loss)

        return {
            "samples": float(n),
            "optim_steps": float(self.optim_steps),
            "mean_v_loss": float(np.mean(v_losses)),
            "mean_q_loss": float(np.mean(q_losses)),
            "mean_pi_loss": float(np.mean(pi_losses)),
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "algorithm": self.name,
            "config": asdict(self.config),
            "optim_steps": self.optim_steps,
            "params": {k: v.tolist() for k, v in self.params.items()},
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> IQLPolicy:
        return cls.from_checkpoint(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_checkpoint(cls, payload: dict[str, Any]) -> IQLPolicy:
        if payload.get("version") != 1 or payload.get("algorithm") != cls.name:
            raise ValueError("unsupported IQL checkpoint")
        policy = cls(IQLConfig(**payload["config"]))
        policy.optim_steps = int(payload.get("optim_steps", 0))
        for name in cls._PARAM_NAMES:
            policy.params[name] = np.asarray(payload["params"][name], dtype=np.float32)
        return policy


def train_iql(
    records: list[dict[str, Any]],
    *,
    encoder: ObservationEncoder | None = None,
    hidden_dim: int = 64,
    learning_rate: float = 1e-3,
    expectile_tau: float = 0.7,
    temperature_beta: float = 3.0,
    epochs: int = 10,
    batch_size: int = 32,
    seed: int = 0,
) -> tuple[IQLPolicy, dict[str, float]]:
    """Train an offline IQLPolicy on exported trajectory records with valid next observations."""
    obs_encoder = encoder or ObservationEncoder(ObservationEncoderConfig())
    transitions = world_model_transitions(records)
    obs_l, act_l, rew_l, next_l, term_l, mask_l = [], [], [], [], [], []
    for row in transitions:
        o, a, no = row.get("observation_t"), row.get("action_t"), row.get("observation_t_plus_1")
        if not isinstance(o, dict) or not isinstance(a, dict) or not isinstance(no, dict):
            continue
        try:
            idx = action_to_discrete_index(ActionRequest.model_validate(a))
        except ValueError:
            continue
        mask = discrete_action_mask(o)
        mask[idx] = 1.0
        obs_l.append(obs_encoder.encode(o))
        act_l.append(idx)
        rew_l.append(float(row.get("reward_t") or 0.0))
        next_l.append(obs_encoder.encode(no))
        term_l.append(bool(row.get("terminated_t")))
        mask_l.append(mask)
    if not obs_l:
        raise ValueError("no complete (obs, action, next_obs) transitions found for IQL")
    policy = IQLPolicy(
        IQLConfig(
            obs_dim=obs_encoder.feature_dim,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            expectile_tau=expectile_tau,
            temperature_beta=temperature_beta,
            epochs=epochs,
            batch_size=batch_size,
        ),
        seed=seed,
    )
    stats = policy.fit_transitions(
        np.stack(obs_l, axis=0).astype(np.float32),
        np.array(act_l, dtype=np.int64),
        np.array(rew_l, dtype=np.float32),
        np.stack(next_l, axis=0).astype(np.float32),
        np.array(term_l, dtype=np.bool_),
        np.stack(mask_l, axis=0).astype(np.float32),
    )
    return policy, stats


@dataclass(frozen=True)
class DecisionTransformerConfig:
    """Configuration for a causal return-to-go conditioned sequence policy (pure NumPy)."""

    obs_dim: int
    num_actions: int = NUM_DISCRETE_ACTIONS
    context_len: int = 8
    embed_dim: int = 32
    rtg_scale: float = 100.0
    learning_rate: float = 2e-3
    max_grad_norm: float = 1.0
    epochs: int = 10
    batch_size: int = 16

    def __post_init__(self) -> None:
        if self.obs_dim < 1 or self.context_len < 1 or self.embed_dim < 4:
            raise ValueError("obs_dim, context_len, and embed_dim must be positive")
        if self.rtg_scale <= 0.0:
            raise ValueError("rtg_scale must be positive")


class DecisionTransformerPolicy:
    """Return-conditioned causal self-attention sequence policy for offline RL."""

    name = "decision_transformer"
    _PARAM_NAMES = ("w_emb", "b_emb", "w_q", "w_k", "w_v", "w_out", "b_out")

    def __init__(self, config: DecisionTransformerConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.optim_steps = 0
        # Token = [scaled_rtg (1), obs (obs_dim), prev_action_onehot (num_actions)]
        self.token_dim = 1 + config.obs_dim + config.num_actions
        se = np.float32(np.sqrt(1.0 / self.token_dim))
        sh = np.float32(np.sqrt(1.0 / config.embed_dim))
        self.params: dict[str, np.ndarray] = {
            "w_emb": (self.rng.standard_normal((self.token_dim, config.embed_dim)) * se).astype(np.float32),
            "b_emb": np.zeros(config.embed_dim, dtype=np.float32),
            "w_q": (self.rng.standard_normal((config.embed_dim, config.embed_dim)) * sh).astype(np.float32),
            "w_k": (self.rng.standard_normal((config.embed_dim, config.embed_dim)) * sh).astype(np.float32),
            "w_v": (self.rng.standard_normal((config.embed_dim, config.embed_dim)) * sh).astype(np.float32),
            "w_out": (self.rng.standard_normal((config.embed_dim, config.num_actions)) * sh).astype(np.float32),
            "b_out": np.zeros(config.num_actions, dtype=np.float32),
        }
        self.adam_m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._history: list[np.ndarray] = []

    def reset_context(self) -> None:
        self._history.clear()

    def build_token(self, rtg: float, encoded_obs: np.ndarray, prev_action: int | None) -> np.ndarray:
        prev_oh = np.zeros(self.config.num_actions, dtype=np.float32)
        if prev_action is not None and 0 <= prev_action < self.config.num_actions:
            prev_oh[prev_action] = 1.0
        rtg_arr = np.array([float(rtg) / self.config.rtg_scale], dtype=np.float32)
        return np.concatenate([rtg_arr, np.asarray(encoded_obs, dtype=np.float32), prev_oh]).astype(np.float32)

    def forward_sequence(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Causal self-attention over (B, T, token_dim) -> logits (B, T, num_actions)."""
        _, seq, _ = tokens.shape
        d = self.config.embed_dim
        emb = np.tanh(tokens @ self.params["w_emb"] + self.params["b_emb"]).astype(np.float32)
        q = (emb @ self.params["w_q"]).astype(np.float32)
        k = (emb @ self.params["w_k"]).astype(np.float32)
        v = (emb @ self.params["w_v"]).astype(np.float32)

        scores = (q @ np.swapaxes(k, -1, -2)) / np.float32(np.sqrt(float(d)))
        causal_mask = np.triu(np.ones((seq, seq), dtype=np.bool_), k=1)
        scores = np.where(causal_mask[None, :, :], np.float32(-1e9), scores)
        scores -= np.max(scores, axis=-1, keepdims=True)
        attn = np.exp(scores).astype(np.float32)
        attn /= np.maximum(np.sum(attn, axis=-1, keepdims=True), np.float32(1e-12))

        ctx = (attn @ v).astype(np.float32)
        hidden = np.tanh(emb + ctx).astype(np.float32)
        logits = (hidden @ self.params["w_out"] + self.params["b_out"]).astype(np.float32)
        if not np.all(np.isfinite(logits)):
            raise FloatingPointError("non-finite logits in DecisionTransformer forward pass")
        return emb, q, k, v, attn, logits

    def act_with_rtg(
        self,
        observation: dict[str, Any],
        encoded_obs: np.ndarray,
        action_mask: np.ndarray,
        *,
        target_return: float,
        prev_action: int | None = None,
    ) -> tuple[int, ActionRequest]:
        """Prompt the policy with target return-to-go R* and return a valid discrete action."""
        tok = self.build_token(target_return, encoded_obs, prev_action)
        self._history.append(tok)
        self._history = self._history[-self.config.context_len :]
        seq_arr = np.stack(self._history, axis=0)[None, :, :]
        _, _, _, _, _, logits = self.forward_sequence(seq_arr)
        last_logits = logits[0, -1]
        masked = np.where(np.asarray(action_mask, dtype=np.float32) > 0.5, last_logits, -np.inf)
        idx = int(np.argmax(masked))
        return idx, resolve_discrete_action(observation, idx)

    def fit_sequences(
        self, token_seqs: np.ndarray, action_seqs: np.ndarray, mask_seqs: np.ndarray
    ) -> dict[str, float]:
        """Train causal Decision Transformer on (N, T, token_dim) sequences via Adam."""
        n, seq, _ = token_seqs.shape
        if n == 0:
            raise ValueError("DecisionTransformer sequence dataset is empty")
        d = self.config.embed_dim
        inv_sqrt_d = np.float32(1.0 / np.sqrt(float(d)))
        losses: list[float] = []
        mb = min(self.config.batch_size, n)

        for _ in range(self.config.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                tok = token_seqs[idx]
                acts = action_seqs[idx]
                masks = mask_seqs[idx]
                bsz = tok.shape[0]

                emb, q, k, v, attn, logits = self.forward_sequence(tok)
                ctx = (attn @ v).astype(np.float32)
                hidden = np.tanh(emb + ctx).astype(np.float32)

                flat_logits = logits.reshape(bsz * seq, self.config.num_actions)
                flat_masks = masks.reshape(bsz * seq, self.config.num_actions)
                flat_acts = acts.reshape(bsz * seq)
                probs, log_probs, _ = MaskedPPOPolicy.masked_probs_and_log_probs(flat_logits, flat_masks)
                rows = np.arange(bsz * seq)
                loss = float(-np.mean(log_probs[rows, flat_acts]))

                d_flat_logits = probs.copy()
                d_flat_logits[rows, flat_acts] -= 1.0
                d_flat_logits = (d_flat_logits * (flat_masks > 0.5).astype(np.float32)) / float(bsz * seq)
                d_logits = d_flat_logits.reshape(bsz, seq, self.config.num_actions)

                grad_w_out = np.einsum("btd,bta->da", hidden, d_logits)
                grad_b_out = np.sum(d_logits, axis=(0, 1))
                d_hidden = d_logits @ self.params["w_out"].T
                d_sum = d_hidden * (1.0 - hidden * hidden)
                d_ctx = d_sum
                d_emb = d_sum.copy()

                d_attn = d_ctx @ np.swapaxes(v, -1, -2)
                d_v = np.swapaxes(attn, -1, -2) @ d_ctx
                d_scores = attn * (d_attn - np.sum(d_attn * attn, axis=-1, keepdims=True))
                d_q = (d_scores @ k) * inv_sqrt_d
                d_k = (np.swapaxes(d_scores, -1, -2) @ q) * inv_sqrt_d

                grad_w_q = np.einsum("bti,btj->ij", emb, d_q)
                grad_w_k = np.einsum("bti,btj->ij", emb, d_k)
                grad_w_v = np.einsum("bti,btj->ij", emb, d_v)
                d_emb += d_q @ self.params["w_q"].T + d_k @ self.params["w_k"].T + d_v @ self.params["w_v"].T
                d_pre_emb = d_emb * (1.0 - emb * emb)
                grad_w_emb = np.einsum("bti,btj->ij", tok, d_pre_emb)
                grad_b_emb = np.sum(d_pre_emb, axis=(0, 1))

                grads = {
                    "w_emb": grad_w_emb,
                    "b_emb": grad_b_emb,
                    "w_q": grad_w_q,
                    "w_k": grad_w_k,
                    "w_v": grad_w_v,
                    "w_out": grad_w_out,
                    "b_out": grad_b_out,
                }
                norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
                clip = min(1.0, self.config.max_grad_norm / (norm + 1e-12))

                self.optim_steps += 1
                t = self.optim_steps
                bc1, bc2 = 1.0 - 0.9**t, 1.0 - 0.999**t
                for name in self._PARAM_NAMES:
                    g = (grads[name] * clip).astype(np.float32)
                    self.adam_m[name] = (0.9 * self.adam_m[name] + 0.1 * g).astype(np.float32)
                    self.adam_v[name] = (0.999 * self.adam_v[name] + 0.001 * (g * g)).astype(np.float32)
                    self.params[name] = (
                        self.params[name]
                        - self.config.learning_rate * (self.adam_m[name] / bc1) / (np.sqrt(self.adam_v[name] / bc2) + 1e-8)
                    ).astype(np.float32)
                losses.append(loss)

        return {"sequences": float(n), "optim_steps": float(self.optim_steps), "final_loss": losses[-1]}

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "algorithm": self.name,
            "config": asdict(self.config),
            "optim_steps": self.optim_steps,
            "params": {k: v.tolist() for k, v in self.params.items()},
        }
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> DecisionTransformerPolicy:
        return cls.from_checkpoint(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_checkpoint(cls, payload: dict[str, Any]) -> DecisionTransformerPolicy:
        if payload.get("version") != 1 or payload.get("algorithm") != cls.name:
            raise ValueError("unsupported Decision Transformer checkpoint")
        policy = cls(DecisionTransformerConfig(**payload["config"]))
        policy.optim_steps = int(payload.get("optim_steps", 0))
        for name in cls._PARAM_NAMES:
            policy.params[name] = np.asarray(payload["params"][name], dtype=np.float32)
        return policy


def train_decision_transformer(
    records: list[dict[str, Any]],
    *,
    encoder: ObservationEncoder | None = None,
    context_len: int = 4,
    embed_dim: int = 32,
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 2e-3,
    seed: int = 0,
) -> tuple[DecisionTransformerPolicy, dict[str, float]]:
    """Group trajectory records by run_id, compute returns-to-go, and fit DecisionTransformerPolicy."""
    obs_encoder = encoder or ObservationEncoder(ObservationEncoderConfig())
    transitions = world_model_transitions(records)
    by_run: dict[str, list[dict[str, Any]]] = {}
    for row in transitions:
        rid = str(row.get("run_id") or "")
        if rid:
            by_run.setdefault(rid, []).append(row)

    policy = DecisionTransformerPolicy(
        DecisionTransformerConfig(
            obs_dim=obs_encoder.feature_dim,
            context_len=context_len,
            embed_dim=embed_dim,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        ),
        seed=seed,
    )
    seq_tokens: list[np.ndarray] = []
    seq_actions: list[np.ndarray] = []
    seq_masks: list[np.ndarray] = []

    for run_rows in by_run.values():
        parsed: list[tuple[np.ndarray, int, float, np.ndarray]] = []
        for row in run_rows:
            o, a = row.get("observation_t"), row.get("action_t")
            if not isinstance(o, dict) or not isinstance(a, dict):
                continue
            try:
                act_idx = action_to_discrete_index(ActionRequest.model_validate(a))
            except ValueError:
                continue
            m = discrete_action_mask(o)
            m[act_idx] = 1.0
            parsed.append((obs_encoder.encode(o), act_idx, float(row.get("reward_t") or 0.0), m))
        if not parsed:
            continue
        # Compute suffix returns-to-go
        rtgs = [0.0] * len(parsed)
        running = 0.0
        for i in range(len(parsed) - 1, -1, -1):
            running += parsed[i][2]
            rtgs[i] = running
        # Build sliding windows of length context_len (left-padded with first step if shorter)
        for end in range(len(parsed)):
            start = max(0, end - context_len + 1)
            win = parsed[start : end + 1]
            win_rtgs = rtgs[start : end + 1]
            toks_w: list[np.ndarray] = []
            acts_w: list[int] = []
            masks_w: list[np.ndarray] = []
            pad_needed = context_len - len(win)
            for _ in range(pad_needed):
                toks_w.append(policy.build_token(win_rtgs[0], win[0][0], None))
                acts_w.append(win[0][1])
                masks_w.append(win[0][3])
            prev_a: int | None = None
            for (o_vec, a_idx, _, m_vec), rtg_val in zip(win, win_rtgs, strict=True):
                toks_w.append(policy.build_token(rtg_val, o_vec, prev_a))
                acts_w.append(a_idx)
                masks_w.append(m_vec)
                prev_a = a_idx
            seq_tokens.append(np.stack(toks_w, axis=0))
            seq_actions.append(np.array(acts_w, dtype=np.int64))
            seq_masks.append(np.stack(masks_w, axis=0))

    if not seq_tokens:
        raise ValueError("no trainable sequences found for DecisionTransformer")
    stats = policy.fit_sequences(
        np.stack(seq_tokens, axis=0).astype(np.float32),
        np.stack(seq_actions, axis=0).astype(np.int64),
        np.stack(seq_masks, axis=0).astype(np.float32),
    )
    return policy, stats
