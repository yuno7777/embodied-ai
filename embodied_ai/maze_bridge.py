"""Maze-style (enlite-ai/maze) architecture bridge for Embodied Worlds.

Implements Maze's core separation of concerns without requiring ``maze-rl`` as a
hard dependency (install optional ``pip install -e ".[maze]"`` for full Maze trainers):
  - ``CoreEnv`` protocol: raw authoritative simulation dynamics (``EmbodiedEnv``)
  - ``ObservationConversionInterface``: maps raw public observations -> flat or Dict spaces
  - ``ActionConversionInterface``: maps policy-level dict/discrete actions -> ``ActionRequest``
  - ``EventService`` & ``KPIRecorder``: typed domain event pub/sub + structured KPI tracking
  - ``EmbodiedMazeEnv``: unified Maze-compatible orchestrator over CoreEnv + SpaceInterfaces + Events
"""
from __future__ import annotations

import importlib.util
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import fmean
from typing import Any, Self

import numpy as np

from .curriculum import path_efficiency
from .gym_adapter import BoxSpaceSpec, DiscreteSpaceSpec
from .logging_utils import MetricLogger
from .observation_encoder import (
    NUM_DISCRETE_ACTIONS,
    NUM_GRID_CHANNELS,
    NUM_SCALAR_FEATURES,
    ObservationEncoder,
    ObservationEncoderConfig,
    discrete_action_mask,
    resolve_discrete_action,
)
from .schemas import ActionRequest
from .slam_memory import SLAM_GRID_CHANNELS, SLAM_SCALAR_FEATURES, EgocentricSLAMConfig, EgocentricSLAMMemory


def has_maze_rl() -> bool:
    """Return True if the optional `maze-rl` (`maze`) package is installed."""
    return importlib.util.find_spec("maze") is not None


# ---------------------------------------------------------------------------
# 1. Event-Driven KPI System (Maze EventService + KPIRecorder)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbodiedEvent:
    """Typed domain event emitted during a simulation step for KPI aggregation."""

    event_type: str
    step: int
    payload: dict[str, Any] = field(default_factory=dict)


class EventService:
    """Lightweight pub/sub event bus decoupled from RL reward computation."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callable[[EmbodiedEvent], None]]] = defaultdict(list)
        self._wildcard: list[Callable[[EmbodiedEvent], None]] = []

    def subscribe(self, event_type: str | None, callback: Callable[[EmbodiedEvent], None]) -> None:
        """Subscribe to a specific event_type, or ``None`` for all events."""
        if event_type is None:
            self._wildcard.append(callback)
        else:
            self._subscribers[event_type].append(callback)

    def emit(self, event: EmbodiedEvent) -> None:
        for cb in self._subscribers.get(event.event_type, ()):
            cb(event)
        for cb in self._wildcard:
            cb(event)


class KPIRecorder:
    """Subscribes to EventService and aggregates domain KPIs across episodes."""

    def __init__(self, event_service: EventService | None = None) -> None:
        self.reset()
        if event_service is not None:
            event_service.subscribe(None, self.on_event)

    def reset(self) -> None:
        self.episodes = 0
        self.escapes = 0
        self.deaths = 0
        self.timeouts = 0
        self.total_steps = 0
        self.invalid_actions = 0
        self.doors_opened = 0
        self.items_picked_up = 0
        self.hazard_hits = 0
        self.total_reward = 0.0
        self._path_efficiencies: list[float] = []

    def on_event(self, event: EmbodiedEvent) -> None:
        et = event.event_type
        if et == "step_completed":
            self.total_steps += 1
            self.total_reward += float(event.payload.get("reward", 0.0))
        elif et == "InvalidAction":
            self.invalid_actions += 1
        elif et == "DoorOpened":
            self.doors_opened += 1
        elif et == "ItemPickedUp":
            self.items_picked_up += 1
        elif et == "HazardTriggered":
            self.hazard_hits += 1
        elif et == "episode_finished":
            self.episodes += 1
            reason = event.payload.get("terminal_reason")
            if reason == "escaped":
                self.escapes += 1
            elif reason == "dead":
                self.deaths += 1
            else:
                self.timeouts += 1
            eff = event.payload.get("path_efficiency")
            if isinstance(eff, (int, float)):
                self._path_efficiencies.append(float(eff))

    def summary(self) -> dict[str, float | int | None]:
        eps = max(self.episodes, 1)
        steps = max(self.total_steps, 1)
        return {
            "episodes": self.episodes,
            "total_steps": self.total_steps,
            "escape_rate": round(self.escapes / eps, 4) if self.episodes else 0.0,
            "survival_rate": round((self.episodes - self.deaths) / eps, 4) if self.episodes else 0.0,
            "invalid_action_rate": round(self.invalid_actions / steps, 4) if self.total_steps else 0.0,
            "doors_opened_per_episode": round(self.doors_opened / eps, 4) if self.episodes else 0.0,
            "items_acquired_per_episode": round(self.items_picked_up / eps, 4) if self.episodes else 0.0,
            "hazard_hits_per_episode": round(self.hazard_hits / eps, 4) if self.episodes else 0.0,
            "mean_episode_reward": round(self.total_reward / eps, 4) if self.episodes else 0.0,
            "mean_path_efficiency": (
                round(float(np.mean(self._path_efficiencies)), 4) if self._path_efficiencies else None
            ),
        }


# ---------------------------------------------------------------------------
# 2. SpaceInterfaces: Observation & Action Conversion
# ---------------------------------------------------------------------------


class ObservationConversionInterface(ABC):
    """Maze-style converter from raw CoreEnv public observation -> RL observation."""

    @abstractmethod
    def space(self) -> Any: ...

    @abstractmethod
    def reset(self, raw_observation: dict[str, Any]) -> Any: ...

    @abstractmethod
    def convert(
        self,
        raw_observation: dict[str, Any],
        *,
        last_action: ActionRequest | None = None,
        action_valid: bool | None = None,
    ) -> Any: ...


class ActionConversionInterface(ABC):
    """Maze-style converter from policy-level action -> CoreEnv ActionRequest."""

    @abstractmethod
    def space(self) -> Any: ...

    @abstractmethod
    def convert(self, policy_action: Any, raw_observation: dict[str, Any]) -> ActionRequest: ...


class DictSpatialObsConversion(ObservationConversionInterface):
    """Structured dictionary observation space preserving spatial grids + scalars + SLAM + mask.

    Matches Maze's native Dict observation convention:
      ``{"scalars": (10,), "grid": (7, H, W), "slam_scalars": (4,), "slam_grid": (6, S, S), "action_mask": (9,)}``
    """

    def __init__(
        self,
        *,
        grid_radius: int = 3,
        use_slam_memory: bool = True,
        slam_radius: int = 5,
        mask_blocked_moves: bool = True,
    ) -> None:
        self.encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=grid_radius))
        self.slam: EgocentricSLAMMemory | None = (
            EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=slam_radius)) if use_slam_memory else None
        )
        self.mask_blocked_moves = mask_blocked_moves

    def space(self) -> dict[str, BoxSpaceSpec]:
        g = self.encoder.grid_size
        spaces: dict[str, BoxSpaceSpec] = {
            "scalars": BoxSpaceSpec(shape=(NUM_SCALAR_FEATURES,), low=0.0, high=1.0),
            "grid": BoxSpaceSpec(shape=(NUM_GRID_CHANNELS, g, g), low=0.0, high=1.0),
            "action_mask": BoxSpaceSpec(shape=(NUM_DISCRETE_ACTIONS,), low=0.0, high=1.0),
        }
        if self.slam is not None:
            s = self.slam.grid_size
            spaces["slam_scalars"] = BoxSpaceSpec(shape=(SLAM_SCALAR_FEATURES,), low=0.0, high=1.0)
            spaces["slam_grid"] = BoxSpaceSpec(shape=(SLAM_GRID_CHANNELS, s, s), low=0.0, high=1.0)
        return spaces

    def _build_dict(self, raw_observation: dict[str, Any]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "scalars": self.encoder.encode_scalars(raw_observation),
            "grid": self.encoder.encode_grid(raw_observation),
            "action_mask": discrete_action_mask(raw_observation, mask_blocked_moves=self.mask_blocked_moves),
        }
        if self.slam is not None:
            out["slam_scalars"] = self.slam.encode_summary_scalars()
            out["slam_grid"] = self.slam.encode_memory_grid()
        return out

    def reset(self, raw_observation: dict[str, Any]) -> dict[str, np.ndarray]:
        if self.slam is not None:
            self.slam.reset(raw_observation)
        return self._build_dict(raw_observation)

    def convert(
        self,
        raw_observation: dict[str, Any],
        *,
        last_action: ActionRequest | None = None,
        action_valid: bool | None = None,
    ) -> dict[str, np.ndarray]:
        if self.slam is not None and last_action is not None:
            self.slam.update(last_action, raw_observation, action_valid=action_valid)
        return self._build_dict(raw_observation)


class FlatVectorObsConversion(ObservationConversionInterface):
    """Flat float32 vector observation conversion (optionally concatenating SLAM memory)."""

    def __init__(self, *, grid_radius: int = 3, use_slam_memory: bool = True, slam_radius: int = 5) -> None:
        self.encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=grid_radius))
        self.slam: EgocentricSLAMMemory | None = (
            EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=slam_radius)) if use_slam_memory else None
        )

    def space(self) -> BoxSpaceSpec:
        dim = self.encoder.feature_dim + (self.slam.feature_dim if self.slam is not None else 0)
        return BoxSpaceSpec(shape=(dim,), low=-1.0, high=1.0)

    def _encode(self, raw_observation: dict[str, Any]) -> np.ndarray:
        base = self.encoder.encode(raw_observation)
        if self.slam is None:
            return base
        return np.concatenate([base, self.slam.encode()]).astype(np.float32, copy=False)

    def reset(self, raw_observation: dict[str, Any]) -> np.ndarray:
        if self.slam is not None:
            self.slam.reset(raw_observation)
        return self._encode(raw_observation)

    def convert(
        self,
        raw_observation: dict[str, Any],
        *,
        last_action: ActionRequest | None = None,
        action_valid: bool | None = None,
    ) -> np.ndarray:
        if self.slam is not None and last_action is not None:
            self.slam.update(last_action, raw_observation, action_valid=action_valid)
        return self._encode(raw_observation)


class DiscreteActionConversion(ActionConversionInterface):
    """Translates Maze-style dict ``{"action": int}`` or raw int/ActionRequest -> ``ActionRequest``."""

    def space(self) -> dict[str, DiscreteSpaceSpec]:
        return {"action": DiscreteSpaceSpec(n=NUM_DISCRETE_ACTIONS)}

    def convert(self, policy_action: Any, raw_observation: dict[str, Any]) -> ActionRequest:
        if isinstance(policy_action, ActionRequest):
            return policy_action
        if isinstance(policy_action, dict):
            if "type" in policy_action:
                return ActionRequest.model_validate(policy_action)
            if "action" in policy_action:
                return resolve_discrete_action(raw_observation, int(policy_action["action"]))
            raise ValueError("policy action dict must contain 'action' or 'type'")
        if isinstance(policy_action, (int, np.integer)):
            return resolve_discrete_action(raw_observation, int(policy_action))
        raise TypeError(f"unsupported policy_action type: {type(policy_action).__name__}")


# ---------------------------------------------------------------------------
# 3. Unified MazeEnv Orchestrator
# ---------------------------------------------------------------------------


class EmbodiedMazeEnv:
    """Maze-compatible orchestrator unifying CoreEnv, SpaceInterfaces, and EventService/KPIs.

    Follows ``enlite-ai/maze``'s ``MazeEnv`` design:
      Policy <-> EmbodiedMazeEnv <-> (SpaceInterfaces + EventService/KPIs) <-> CoreEnv (Rust)
    """

    def __init__(
        self,
        core_env: Any,
        *,
        obs_conversion: ObservationConversionInterface | None = None,
        action_conversion: ActionConversionInterface | None = None,
        event_service: EventService | None = None,
        kpi_recorder: KPIRecorder | None = None,
    ) -> None:
        self.core_env = core_env
        self.obs_conversion = obs_conversion or DictSpatialObsConversion()
        self.action_conversion = action_conversion or DiscreteActionConversion()
        self.event_service = event_service or EventService()
        self.kpi_recorder = kpi_recorder or KPIRecorder(self.event_service)
        self._last_raw_obs: dict[str, Any] = {}
        self._last_world_manifest: dict[str, Any] | None = None
        self._step_in_episode = 0

    @property
    def observation_space(self) -> Any:
        return self.obs_conversion.space()

    @property
    def action_space(self) -> Any:
        return self.action_conversion.space()

    def reset(
        self, *, seed: int = 42, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        if options is not None:
            raw_obs, info = self.core_env.reset(seed=seed, options=options)
        else:
            raw_obs, info = self.core_env.reset(seed=seed)
        self._last_raw_obs = raw_obs
        self._last_world_manifest = info.get("world_manifest") if isinstance(info, dict) else None
        self._step_in_episode = 0
        converted = self.obs_conversion.reset(raw_obs)
        return converted, dict(info)

    def step(self, policy_action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        action_req = self.action_conversion.convert(policy_action, self._last_raw_obs)
        raw_obs, reward, terminated, truncated, info = self.core_env.step(action_req)
        self._step_in_episode += 1
        self._last_raw_obs = raw_obs

        action_valid = info.get("action_valid")
        converted = self.obs_conversion.convert(
            raw_obs,
            last_action=action_req,
            action_valid=action_valid if isinstance(action_valid, bool) else None,
        )

        # Emit typed Maze-style domain events for KPI tracking
        self.event_service.emit(
            EmbodiedEvent("step_completed", self._step_in_episode, {"reward": float(reward)})
        )
        for ev in info.get("events", []):
            if isinstance(ev, dict) and isinstance(ev.get("type"), str):
                self.event_service.emit(EmbodiedEvent(ev["type"], self._step_in_episode, ev))
        if terminated or truncated:
            eff = path_efficiency(self._step_in_episode, self._last_world_manifest)
            self.event_service.emit(
                EmbodiedEvent(
                    "episode_finished",
                    self._step_in_episode,
                    {
                        "terminal_reason": info.get("terminal_reason"),
                        "steps": self._step_in_episode,
                        "path_efficiency": eff,
                    },
                )
            )

        out_info = dict(info)
        out_info["kpis"] = self.kpi_recorder.summary()
        return converted, float(reward), bool(terminated), bool(truncated), out_info

    def get_kpis(self) -> dict[str, float | int | None]:
        return self.kpi_recorder.summary()

    def close(self) -> None:
        if hasattr(self.core_env, "close"):
            self.core_env.close()

    def __enter__(self) -> Self:
        if hasattr(self.core_env, "__enter__"):
            self.core_env.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        if hasattr(self.core_env, "__exit__"):
            self.core_env.__exit__(*args)
        else:
            self.close()


# ---------------------------------------------------------------------------
# 4. Composable Maze Wrappers & KPI Rollout Runner
# ---------------------------------------------------------------------------


class RewardScalingMazeWrapper:
    """Maze-style composable reward scaling/clipping wrapper preserving raw reward."""

    def __init__(self, env: Any, *, scale: float = 1.0, clip: float | None = None) -> None:
        if scale <= 0.0 or not np.isfinite(scale):
            raise ValueError("scale must be positive and finite")
        self.env = env
        self.scale = float(scale)
        self.clip = float(clip) if clip is not None else None

    def reset(self, *, seed: int = 42, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        return self.env.reset(seed=seed, options=options)

    def step(self, policy_action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(policy_action)
        scaled = float(reward) * self.scale
        if self.clip is not None:
            scaled = float(np.clip(scaled, -self.clip, self.clip))
        out_info = dict(info)
        out_info["raw_reward"] = float(reward)
        return obs, scaled, terminated, truncated, out_info

    def get_kpis(self) -> dict[str, float | int | None]:
        return self.env.get_kpis()

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> Self:
        self.env.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        self.env.__exit__(*args)


class KPILoggingMazeWrapper:
    """Streams episode-end KPI summaries from EmbodiedMazeEnv into any MetricLogger."""

    def __init__(self, env: Any, logger: MetricLogger) -> None:
        self.env = env
        self.logger = logger
        self._episodes_logged = 0

    def reset(self, *, seed: int = 42, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        return self.env.reset(seed=seed, options=options)

    def step(self, policy_action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(policy_action)
        if terminated or truncated:
            self._episodes_logged += 1
            kpis = self.env.get_kpis()
            numeric: dict[str, float | int | str] = {
                str(k): v for k, v in kpis.items() if isinstance(v, (int, float))
            }
            self.logger.log(numeric, step=self._episodes_logged)
        return obs, reward, terminated, truncated, info

    def get_kpis(self) -> dict[str, float | int | None]:
        return self.env.get_kpis()

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> Self:
        self.env.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        self.env.__exit__(*args)


class MazeRolloutRunner:
    """Deterministic rollout runner collecting both latency/Hz and Maze EventService KPIs."""

    def __init__(self, env_factory: Callable[[], EmbodiedMazeEnv]) -> None:
        self.env_factory = env_factory

    def evaluate(
        self,
        policy_fn: Callable[[Any], Any],
        seeds: list[int],
        *,
        max_steps: int = 128,
    ) -> dict[str, Any]:
        if not seeds or max_steps < 1:
            raise ValueError("seeds must be non-empty and max_steps >= 1")
        latencies_ms: list[float] = []
        with self.env_factory() as env:
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                for _ in range(max_steps):
                    t0 = time.perf_counter()
                    action = policy_fn(obs)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    obs, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        break
            kpis = env.get_kpis()
        mean_ms = float(fmean(latencies_ms)) if latencies_ms else 0.0
        return {
            "seeds": list(seeds),
            "mean_inference_latency_ms": round(mean_ms, 4),
            "inference_hz": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else None,
            "kpis": kpis,
        }
