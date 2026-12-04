"""Optional Gymnasium-compatible environment adapter for external RL libraries (SB3, CleanRL, TorchRL)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from .environment import EmbodiedEnv, EmbodiedEnvConfig
from .observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    EncodedEnvWrapper,
    ObservationEncoder,
    ObservationEncoderConfig,
    resolve_discrete_action,
)


@dataclass(frozen=True)
class BoxSpaceSpec:
    """Lightweight fallback Box space descriptor when gymnasium is not installed."""

    shape: tuple[int, ...]
    low: float = -1.0
    high: float = 1.0
    dtype: Any = np.float32


@dataclass(frozen=True)
class DiscreteSpaceSpec:
    """Lightweight fallback Discrete space descriptor when gymnasium is not installed."""

    n: int


def _make_spaces(obs_dim: int, num_actions: int) -> tuple[Any, Any]:
    try:
        import gymnasium as gym  # type: ignore[import-not-found]

        obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        act_space = gym.spaces.Discrete(num_actions)
        return obs_space, act_space
    except ImportError:
        return BoxSpaceSpec(shape=(obs_dim,)), DiscreteSpaceSpec(n=num_actions)


class GymnasiumEmbodiedEnv:
    """Gymnasium-compatible discrete-action vector-observation wrapper over EmbodiedEnv.

    Exposes ``observation_space``, ``action_space``, ``reset(seed, options)``,
    ``step(action_index)``, ``action_masks()`` (for sb3-contrib MaskablePPO),
    and ``close()``. Works out of the box even when ``gymnasium`` is not installed.
    """

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(
        self,
        env_config: EmbodiedEnvConfig | None = None,
        *,
        env: Any | None = None,
        grid_radius: int = 3,
        num_frames: int = 1,
        use_slam_memory: bool = True,
        slam_radius: int = 5,
        reward_scale: float = 1.0,
        reward_clip: float | None = None,
    ) -> None:
        base_env = env if env is not None else EmbodiedEnv(env_config)
        self._wrapped = EncodedEnvWrapper(
            base_env,
            encoder=ObservationEncoder(ObservationEncoderConfig(grid_radius=grid_radius)),
            num_frames=num_frames,
            reward_scale=reward_scale,
            reward_clip=reward_clip,
            use_slam_memory=use_slam_memory,
            slam_radius=slam_radius,
        )
        self.observation_space, self.action_space = _make_spaces(
            self._wrapped.observation_dim, NUM_DISCRETE_ACTIONS
        )
        self._last_obs: dict[str, Any] = {}
        self._last_mask: np.ndarray = np.ones(NUM_DISCRETE_ACTIONS, dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        """Boolean mask of valid actions compatible with sb3-contrib MaskablePPO."""
        return (self._last_mask > 0.5).astype(np.bool_)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        effective_seed = 42 if seed is None else int(seed)
        obs, info = self._wrapped.reset(seed=effective_seed, options=options)
        self._last_obs = obs
        self._last_mask = info["action_mask"]
        return info["encoded_observation"], info

    def step(self, action: int | np.integer[Any]) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_req = resolve_discrete_action(self._last_obs, int(action))
        obs, reward, terminated, truncated, info = self._wrapped.step(action_req)
        self._last_obs = obs
        self._last_mask = info["action_mask"]
        return info["encoded_observation"], float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self._wrapped.close()
