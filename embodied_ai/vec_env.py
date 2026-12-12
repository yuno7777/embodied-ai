"""Parallel vectorized environment runner with Gymnasium-style auto-reset."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Self

import numpy as np

from .schemas import ActionRequest


def to_torch_if_available(array: np.ndarray, *, device: str = "cpu") -> Any:
    """Optional PyTorch hook: convert a NumPy array to a torch.Tensor if torch is installed."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError("PyTorch is not installed; install torch to use GPU/PyTorch tensors") from error
    return torch.as_tensor(array, device=device)


class VecEmbodiedEnv:
    """Runs N EmbodiedEnv (or EncodedEnvWrapper) instances concurrently.

    Supports batched ``reset_all`` and ``step_all`` with automatic episode reset
    on ``terminated | truncated`` (preserving ``final_observation`` and
    ``final_info`` in the returned info dict for exact bootstrapping).
    """

    def __init__(
        self,
        env_factory: Callable[[], Any],
        num_envs: int,
        *,
        max_workers: int | None = None,
        auto_reset: bool = True,
        seed_stride: int = 1,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = num_envs
        self.auto_reset = auto_reset
        self.seed_stride = max(1, seed_stride)
        self.envs = [env_factory() for _ in range(num_envs)]
        self._executor = ThreadPoolExecutor(max_workers=min(max_workers or num_envs, num_envs))
        self._next_seeds: list[int] = list(range(num_envs))

    def reset_all(
        self,
        seeds: list[int] | None = None,
        options_list: Sequence[dict[str, Any] | None] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if seeds is None:
            seeds = list(range(self.num_envs))
        if len(seeds) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} seeds, got {len(seeds)}")
        self._next_seeds = [s + self.num_envs * self.seed_stride for s in seeds]
        opts = options_list if options_list is not None else [None] * self.num_envs
        if len(opts) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} options entries, got {len(opts)}")

        def _reset_one(idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
            opt = opts[idx]
            if opt is not None:
                return self.envs[idx].reset(seed=seeds[idx], options=opt)
            return self.envs[idx].reset(seed=seeds[idx])

        results = list(self._executor.map(_reset_one, range(self.num_envs)))
        observations = [r[0] for r in results]
        infos = [r[1] for r in results]
        return observations, infos

    def step_all(
        self,
        actions: list[ActionRequest | dict[str, Any]],
        *,
        reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if len(actions) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {len(actions)}")

        def _step_one(idx: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            obs, reward, terminated, truncated, info = self.envs[idx].step(actions[idx])
            if self.auto_reset and (terminated or truncated):
                final_obs = obs
                final_info = dict(info)
                next_seed = self._next_seeds[idx]
                self._next_seeds[idx] += self.num_envs * self.seed_stride
                opts = reset_options_for_seed(next_seed) if reset_options_for_seed else None
                if opts is not None:
                    obs, reset_info = self.envs[idx].reset(seed=next_seed, options=opts)
                else:
                    obs, reset_info = self.envs[idx].reset(seed=next_seed)
                info = dict(reset_info)
                info["final_observation"] = final_obs
                info["final_info"] = final_info
            return obs, float(reward), bool(terminated), bool(truncated), info

        results = list(self._executor.map(_step_one, range(self.num_envs)))
        observations = [r[0] for r in results]
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terminated = np.array([r[2] for r in results], dtype=np.bool_)
        truncated = np.array([r[3] for r in results], dtype=np.bool_)
        infos = [r[4] for r in results]
        return observations, rewards, terminated, truncated, infos

    @staticmethod
    def stack_encoded(infos: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """Stack ``encoded_observation`` and ``action_mask`` across all N envs into (N, D) and (N, A)."""
        obs = np.stack([info["encoded_observation"] for info in infos], axis=0, dtype=np.float32, casting="unsafe")
        masks = np.stack([info["action_mask"] for info in infos], axis=0, dtype=np.float32, casting="unsafe")
        return obs, masks

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        for env in self.envs:
            if hasattr(env, "close"):
                env.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
