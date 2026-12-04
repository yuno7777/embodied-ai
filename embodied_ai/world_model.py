"""Learned linear latent world model and bounded-depth MPC lookahead planner."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    ObservationEncoder,
    ObservationEncoderConfig,
    discrete_action_mask,
    resolve_discrete_action,
)
from .schemas import ActionRequest, AgentDecision, AgentMetadata, PlannerMetadata


class LinearWorldModel:
    """Fast ridge-regressed transition & reward model: (obs_t, onehot(a_t)) -> (obs_{t+1}, r_t)."""

    def __init__(self, obs_dim: int, num_actions: int = NUM_DISCRETE_ACTIONS, *, l2_reg: float = 1e-2) -> None:
        if obs_dim < 1 or num_actions < 1 or l2_reg <= 0:
            raise ValueError("obs_dim, num_actions, and l2_reg must be positive")
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.l2_reg = float(l2_reg)
        in_dim = obs_dim + num_actions + 1  # +1 bias
        self.w_obs = np.zeros((in_dim, obs_dim), dtype=np.float32)
        self.w_rew = np.zeros(in_dim, dtype=np.float32)
        self.fitted = False

    def _design_matrix(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        a = np.asarray(actions, dtype=np.int64).reshape(-1)
        one_hot = np.zeros((x.shape[0], self.num_actions), dtype=np.float32)
        one_hot[np.arange(x.shape[0]), a] = 1.0
        bias = np.ones((x.shape[0], 1), dtype=np.float32)
        return np.concatenate([x, one_hot, bias], axis=1)

    def fit(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        next_observations: np.ndarray,
        rewards: np.ndarray,
    ) -> dict[str, float]:
        """Closed-form ridge regression over (obs, action) -> (delta_obs, reward)."""
        design = self._design_matrix(observations, actions).astype(np.float64)
        obs_t = np.asarray(observations, dtype=np.float64)
        delta_target = np.asarray(next_observations, dtype=np.float64) - obs_t
        rew_target = np.asarray(rewards, dtype=np.float64).reshape(-1)

        gram = design.T @ design + self.l2_reg * np.eye(design.shape[1], dtype=np.float64)
        self.w_obs = np.linalg.solve(gram, design.T @ delta_target).astype(np.float32)
        self.w_rew = np.linalg.solve(gram, design.T @ rew_target).astype(np.float32)
        self.fitted = True

        pred_next, pred_rew = self.predict(observations, actions)
        obs_mse = float(np.mean((pred_next - np.asarray(next_observations, dtype=np.float32)) ** 2))
        rew_mse = float(np.mean((pred_rew - np.asarray(rewards, dtype=np.float32)) ** 2))
        return {"obs_mse": obs_mse, "reward_mse": rew_mse, "samples": float(design.shape[0])}

    def predict(self, observations: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict (next_observations, rewards) from (observations, actions)."""
        x = np.asarray(observations, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        design = self._design_matrix(x, actions)
        pred_next = np.clip(x + design @ self.w_obs, 0.0, 1.0).astype(np.float32)
        pred_rew = (design @ self.w_rew).astype(np.float32)
        return pred_next, pred_rew


class EnsembleWorldModel:
    """Bootstrapped ensemble of K LinearWorldModels estimating epistemic reward uncertainty."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = NUM_DISCRETE_ACTIONS,
        *,
        num_models: int = 5,
        l2_reg: float = 1e-2,
        seed: int = 0,
    ) -> None:
        if num_models < 2:
            raise ValueError("EnsembleWorldModel requires num_models >= 2")
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.rng = np.random.default_rng(seed)
        self.models = [LinearWorldModel(obs_dim, num_actions, l2_reg=l2_reg) for _ in range(num_models)]
        self.fitted = False

    def fit(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        next_observations: np.ndarray,
        rewards: np.ndarray,
    ) -> dict[str, float]:
        n = observations.shape[0]
        if n < 2:
            raise ValueError("EnsembleWorldModel requires at least 2 transitions")
        obs_mses: list[float] = []
        rew_mses: list[float] = []
        for model in self.models:
            idx = self.rng.integers(0, n, size=n)
            stats = model.fit(observations[idx], actions[idx], next_observations[idx], rewards[idx])
            obs_mses.append(stats["obs_mse"])
            rew_mses.append(stats["reward_mse"])
        self.fitted = True
        return {
            "num_models": float(len(self.models)),
            "mean_obs_mse": float(np.mean(obs_mses)),
            "mean_reward_mse": float(np.mean(rew_mses)),
        }

    def predict_with_uncertainty(
        self, observations: np.ndarray, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean_next_obs, mean_reward, std_reward) across ensemble members."""
        next_preds: list[np.ndarray] = []
        rew_preds: list[np.ndarray] = []
        for model in self.models:
            no, rw = model.predict(observations, actions)
            next_preds.append(no)
            rew_preds.append(rw)
        stacked_obs = np.stack(next_preds, axis=0)
        stacked_rew = np.stack(rew_preds, axis=0)
        return (
            np.mean(stacked_obs, axis=0).astype(np.float32),
            np.mean(stacked_rew, axis=0).astype(np.float32),
            np.std(stacked_rew, axis=0).astype(np.float32),
        )

    def predict(self, observations: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean_next, mean_rew, _ = self.predict_with_uncertainty(observations, actions)
        return mean_next, mean_rew


class MPCWorldModelPlanner:
    """Random-shooting / bounded-horizon MPC planner emitting auditable PlannerMetadata.

    Supports both single ``LinearWorldModel`` and uncertainty-aware ``EnsembleWorldModel``:
    set ``uncertainty_coef < 0`` for pessimistic/risk-averse planning or ``> 0`` for
    optimistic active exploration.
    """

    name = "mpc_world_model"

    def __init__(
        self,
        world_model: LinearWorldModel | EnsembleWorldModel,
        *,
        encoder: ObservationEncoder | None = None,
        horizon: int = 3,
        num_rollouts: int = 16,
        discount: float = 0.95,
        uncertainty_coef: float = 0.0,
        seed: int = 0,
    ) -> None:
        if horizon < 1 or num_rollouts < 1:
            raise ValueError("horizon and num_rollouts must be >= 1")
        self.world_model = world_model
        self.encoder = encoder or ObservationEncoder(ObservationEncoderConfig())
        self.horizon = horizon
        self.num_rollouts = num_rollouts
        self.discount = float(discount)
        self.uncertainty_coef = float(uncertainty_coef)
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def _step_model(self, states: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(self.world_model, EnsembleWorldModel):
            next_s, mean_r, std_r = self.world_model.predict_with_uncertainty(states, actions)
            return next_s, (mean_r + self.uncertainty_coef * std_r).astype(np.float32)
        return self.world_model.predict(states, actions)

    def decide(self, observation: dict[str, Any]) -> AgentDecision:
        """Select the best valid action via bounded lookahead and return PlannerMetadata."""
        started = time.perf_counter()
        encoded = self.encoder.encode(observation)
        mask = discrete_action_mask(observation)
        valid_actions = np.flatnonzero(mask > 0.5)
        if valid_actions.size == 0:
            valid_actions = np.array([5], dtype=np.int64)

        best_action = int(valid_actions[0])
        best_value = -np.inf
        expanded_nodes = 0

        for first_action in valid_actions:
            states = np.repeat(encoded[None, :], self.num_rollouts, axis=0)
            first_vec = np.full(self.num_rollouts, int(first_action), dtype=np.int64)
            states, rewards = self._step_model(states, first_vec)
            total_returns = rewards.astype(np.float64)
            expanded_nodes += self.num_rollouts

            gamma = self.discount
            for _ in range(1, self.horizon):
                rand_acts = self.rng.choice(valid_actions, size=self.num_rollouts)
                states, step_rewards = self._step_model(states, rand_acts)
                total_returns += gamma * step_rewards
                gamma *= self.discount
                expanded_nodes += self.num_rollouts

            mean_ret = float(np.mean(total_returns))
            if mean_ret > best_value:
                best_value = mean_ret
                best_action = int(first_action)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        action_req = resolve_discrete_action(observation, best_action)
        return AgentDecision(
            action=action_req,
            decision_summary=f"MPC lookahead (H={self.horizon}) selected {action_req.type}.",
            agent_metadata=AgentMetadata(
                value_estimate=round(float(best_value), 4),
                planner=PlannerMetadata(
                    name=self.name,
                    expanded_nodes=expanded_nodes,
                    planning_time_ms=round(elapsed_ms, 4),
                ),
            ),
        )

    def act(self, observation: dict[str, Any]) -> ActionRequest:
        return self.decide(observation).action

    def choose_action(self, observation: dict[str, Any]) -> ActionRequest:
        return self.act(observation)
