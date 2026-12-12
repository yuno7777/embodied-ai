"""Auto-selecting environment factory preferring in-process PyO3 `sim_py` over HTTP."""
from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable, Sequence
from typing import Any, Self

import numpy as np

from .environment import EmbodiedEnv, EmbodiedEnvConfig, ObservationMode
from .schemas import ActionRequest
from .vec_env import VecEmbodiedEnv


def has_sim_py() -> bool:
    """Return True if the compiled Rust PyO3 `sim_py` extension is importable."""
    return importlib.util.find_spec("sim_py") is not None


class FastEmbodiedEnv:
    """In-process Rust `sim-core` wrapper matching the exact `EmbodiedEnv` contract."""

    def __init__(
        self,
        *,
        observation_mode: ObservationMode = "normal",
        generator_config: dict[str, Any] | None = None,
        reward_config: dict[str, int] | None = None,
    ) -> None:
        try:
            import sim_py  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "sim_py extension is not built; run `cd rust/crates/sim-py && maturin develop --release`"
            ) from error
        self._cycling = bool(generator_config and generator_config.get("cycling_hazards"))
        self._native = sim_py.PyEmbodiedEnv(
            observation_mode=observation_mode,
            generator_config_json=json.dumps(generator_config) if generator_config is not None else None,
            reward_config_json=json.dumps(reward_config) if reward_config is not None else None,
        )
        self._done = False

    def reset(
        self, *, seed: int = 42, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        _ = options
        obs_json, info_json = self._native.reset(int(seed))
        self._done = False
        info = json.loads(info_json)
        if self._cycling and not info["world_manifest"]["generator_config"].get("cycling_hazards"):
            raise RuntimeError("rebuild sim_py to enable cycling hazards")
        return json.loads(obs_json), info

    def step(
        self, action: ActionRequest | dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        req = action if isinstance(action, ActionRequest) else ActionRequest.model_validate(action)
        obs_json, reward, terminated, truncated, info_json = self._native.step(
            req.model_dump_json(exclude_none=True)
        )
        self._done = bool(terminated or truncated)
        return json.loads(obs_json), float(reward), bool(terminated), bool(truncated), json.loads(info_json)

    def close(self) -> None:
        return

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def make_env(
    config: EmbodiedEnvConfig | None = None,
    *,
    prefer_native: bool = True,
    generator_config: dict[str, Any] | None = None,
) -> FastEmbodiedEnv | EmbodiedEnv:
    """Return `FastEmbodiedEnv` (PyO3) when available and requested, else HTTP `EmbodiedEnv`."""
    cfg = config or EmbodiedEnvConfig()
    if prefer_native and has_sim_py() and cfg.scenario_id is None:
        return FastEmbodiedEnv(
            observation_mode=cfg.observation_mode,
            generator_config=generator_config,
            reward_config=cfg.reward_config,
        )
    return EmbodiedEnv(cfg)


class FastVecEnv:
    """In-process Rust `sim_py.PyVecEnv` wrapper matching the `VecEmbodiedEnv` API."""

    def __init__(
        self,
        num_envs: int,
        *,
        observation_mode: ObservationMode = "normal",
        auto_reset: bool = True,
        generator_config: dict[str, Any] | None = None,
        reward_config: dict[str, int] | None = None,
    ) -> None:
        try:
            import sim_py  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "sim_py extension is not built; run `cd rust/crates/sim-py && maturin develop --release`"
            ) from error
        self.num_envs = num_envs
        self._native = sim_py.PyVecEnv(
            num_envs=num_envs,
            observation_mode=observation_mode,
            auto_reset=auto_reset,
            generator_config_json=json.dumps(generator_config) if generator_config is not None else None,
            reward_config_json=json.dumps(reward_config) if reward_config is not None else None,
        )

    def reset_all(
        self,
        seeds: list[int] | None = None,
        options_list: Sequence[dict[str, Any] | None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        _ = options_list
        eff_seeds = seeds if seeds is not None else list(range(self.num_envs))
        obs_jsons, info_jsons = self._native.reset_all([int(s) for s in eff_seeds])
        return [json.loads(o) for o in obs_jsons], [json.loads(i) for i in info_jsons]

    def step_all(
        self,
        actions: list[ActionRequest | dict[str, Any]],
        *,
        reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        _ = reset_options_for_seed
        encoded_actions = [
            (a if isinstance(a, ActionRequest) else ActionRequest.model_validate(a)).model_dump_json(exclude_none=True)
            for a in actions
        ]
        obs_jsons, rewards, term, trunc, info_jsons = self._native.step_all(encoded_actions)
        return (
            [json.loads(o) for o in obs_jsons],
            np.asarray(rewards, dtype=np.float32),
            np.asarray(term, dtype=np.bool_),
            np.asarray(trunc, dtype=np.bool_),
            [json.loads(i) for i in info_jsons],
        )

    def close(self) -> None:
        return

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def make_vec_env(
    num_envs: int,
    config: EmbodiedEnvConfig | None = None,
    *,
    prefer_native: bool = True,
    auto_reset: bool = True,
    generator_config: dict[str, Any] | None = None,
) -> FastVecEnv | VecEmbodiedEnv:
    """Return native `FastVecEnv` (PyO3) when compiled, else threaded HTTP `VecEmbodiedEnv`."""
    cfg = config or EmbodiedEnvConfig()
    if prefer_native and has_sim_py() and cfg.scenario_id is None:
        return FastVecEnv(
            num_envs=num_envs,
            observation_mode=cfg.observation_mode,
            auto_reset=auto_reset,
            generator_config=generator_config,
            reward_config=cfg.reward_config,
        )
    return VecEmbodiedEnv(lambda: EmbodiedEnv(cfg), num_envs=num_envs, auto_reset=auto_reset)
