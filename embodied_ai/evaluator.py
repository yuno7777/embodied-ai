"""Deterministic policy evaluation harness with latency/Hz metrics and rollout export."""
from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any

import numpy as np

from .benchmark import wilson_interval
from .dqn import DuelingDQNPolicy
from .learning import MLPQPolicy, TabularQPolicy
from .observation_encoder import (
    EncodedEnvWrapper,
    ObservationEncoder,
    ObservationEncoderConfig,
)
from .offline_rl import BehaviorCloningPolicy, DecisionTransformerPolicy, IQLPolicy
from .ppo import MaskedPPOPolicy
from .schemas import ActionRequest


def _select_eval_action(
    policy: Any,
    observation: dict[str, Any],
    encoded_obs: np.ndarray | None,
    action_mask: np.ndarray | None,
    *,
    target_return: float = 50.0,
    prev_action: int | None = None,
) -> tuple[ActionRequest, int | None]:
    """Invoke a policy strictly in deterministic/greedy evaluation mode."""
    if isinstance(policy, DecisionTransformerPolicy):
        if encoded_obs is None or action_mask is None:
            raise RuntimeError("DecisionTransformerPolicy evaluation requires encoded_obs and action_mask")
        idx, action = policy.act_with_rtg(
            observation,
            encoded_obs,
            action_mask,
            target_return=target_return,
            prev_action=prev_action,
        )
        return action, idx
    if isinstance(policy, MaskedPPOPolicy):
        if encoded_obs is None or action_mask is None:
            raise RuntimeError("MaskedPPOPolicy evaluation requires encoded_obs and action_mask")
        idx, action, _, _ = policy.act_encoded(observation, encoded_obs, action_mask, greedy=True)
        return action, idx
    if isinstance(policy, (MLPQPolicy, DuelingDQNPolicy, BehaviorCloningPolicy, IQLPolicy)):
        if encoded_obs is None or action_mask is None:
            raise RuntimeError(f"{policy.__class__.__name__} evaluation requires encoded_obs and action_mask")
        idx, action = policy.act_encoded(observation, encoded_obs, action_mask, greedy=True)
        return action, idx
    if isinstance(policy, TabularQPolicy):
        return policy.act_greedy(observation), None
    if hasattr(policy, "act_greedy"):
        action = policy.act_greedy(observation)
    elif hasattr(policy, "act"):
        action = policy.act(observation)
    else:
        action = policy.choose_action(observation)
    validated = action if isinstance(action, ActionRequest) else ActionRequest.model_validate(action)
    return validated, None


def evaluate_policy(
    environment_factory: Callable[[], Any],
    policy: Any,
    seeds: list[int],
    *,
    max_steps: int = 128,
    encoder: ObservationEncoder | None = None,
    num_frames: int = 1,
    use_slam_memory: bool = False,
    slam_radius: int = 5,
    target_return: float = 50.0,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
    export_trajectories_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic fixed-seed evaluation and return structured research metrics.

    Measures:
      - success_rate (+ Wilson 95% CI)
      - mean_episode_return, std_episode_return
      - mean_episode_length
      - invalid_action_rate
      - mean_inference_latency_ms, p95_inference_latency_ms, inference_hz
      - terminal_reasons breakdown
    Optionally writes step-level rollout trajectories to ``export_trajectories_path``.
    """
    if not seeds or max_steps < 1:
        raise ValueError("evaluation requires non-empty seeds and positive max_steps")

    use_encoder = (
        isinstance(
            policy,
            (MLPQPolicy, DuelingDQNPolicy, MaskedPPOPolicy, BehaviorCloningPolicy, IQLPolicy, DecisionTransformerPolicy),
        )
        or encoder is not None
    )
    obs_encoder = encoder or (ObservationEncoder(ObservationEncoderConfig()) if use_encoder else None)

    episodes: list[dict[str, Any]] = []
    step_latencies_ms: list[float] = []
    trajectory_rows: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    total_invalid_actions = 0
    total_steps = 0

    raw_env = environment_factory()
    env: Any = (
        EncodedEnvWrapper(
            raw_env,
            encoder=obs_encoder,
            num_frames=num_frames,
            use_slam_memory=use_slam_memory,
            slam_radius=slam_radius,
        )
        if use_encoder and obs_encoder is not None
        else raw_env
    )

    with env:
        for seed in seeds:
            if isinstance(policy, DecisionTransformerPolicy):
                policy.reset_context()
            elif not isinstance(
                policy,
                (TabularQPolicy, MLPQPolicy, DuelingDQNPolicy, MaskedPPOPolicy, BehaviorCloningPolicy, IQLPolicy),
            ) and hasattr(policy, "reset"):
                policy.reset(seed)
            options = reset_options_for_seed(seed) if reset_options_for_seed else None
            if options is not None:
                observation, reset_info = env.reset(seed=seed, options=options)
            else:
                observation, reset_info = env.reset(seed=seed)

            encoded = reset_info.get("encoded_observation")
            action_mask = reset_info.get("action_mask")
            episode_return = 0.0
            remaining_rtg = float(target_return)
            prev_act_idx: int | None = None
            episode_invalid = 0
            last_info: dict[str, Any] = {}
            ep_started = time.perf_counter()
            terminal_reason: str | None = "evaluator_step_limit"
            steps_taken = max_steps

            for step in range(1, max_steps + 1):
                infer_started = time.perf_counter()
                action, prev_act_idx = _select_eval_action(
                    policy,
                    observation,
                    encoded,
                    action_mask,
                    target_return=remaining_rtg,
                    prev_action=prev_act_idx,
                )
                infer_ms = (time.perf_counter() - infer_started) * 1000.0
                step_latencies_ms.append(infer_ms)

                next_obs, reward, terminated, truncated, info = env.step(action)
                raw_reward = float(info.get("raw_reward", reward))
                episode_return += raw_reward
                remaining_rtg -= raw_reward
                total_steps += 1
                action_counts[action.type] += 1
                if info.get("action_valid") is False:
                    episode_invalid += 1
                    total_invalid_actions += 1

                if export_trajectories_path is not None:
                    trajectory_rows.append(
                        {
                            "seed": seed,
                            "step": step,
                            "action": action.model_dump(exclude_none=True),
                            "reward": raw_reward,
                            "terminated": terminated,
                            "truncated": truncated,
                            "terminal_reason": info.get("terminal_reason"),
                            "inference_latency_ms": round(infer_ms, 4),
                        }
                    )

                last_info = info
                observation = next_obs
                encoded = info.get("encoded_observation")
                action_mask = info.get("action_mask")
                if terminated or truncated:
                    terminal_reason = info.get("terminal_reason")
                    steps_taken = step
                    break

            ep_elapsed_ms = (time.perf_counter() - ep_started) * 1000.0
            metrics = (
                last_info.get("evaluator", {}).get("metrics", {})
                if isinstance(last_info.get("evaluator"), dict)
                else {}
            )
            episodes.append(
                {
                    "seed": seed,
                    "steps": steps_taken,
                    "episode_return": episode_return,
                    "terminal_reason": terminal_reason,
                    "success": terminal_reason == "escaped",
                    "planner_interventions": getattr(policy, "interventions", 0),
                    "invalid_actions": metrics.get("invalid_actions", episode_invalid),
                    "exploration_coverage": metrics.get("exploration_coverage"),
                    "resource_efficiency": metrics.get("resource_efficiency"),
                    "episode_elapsed_ms": round(ep_elapsed_ms, 3),
                }
            )

    if export_trajectories_path is not None:
        export_trajectories_path.parent.mkdir(parents=True, exist_ok=True)
        export_trajectories_path.write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in trajectory_rows) + ("\n" if trajectory_rows else ""),
            encoding="utf-8",
        )

    returns = [float(ep["episode_return"]) for ep in episodes]
    lengths = [float(ep["steps"]) for ep in episodes]
    successes = sum(1 for ep in episodes if ep["success"])
    mean_infer_ms = float(fmean(step_latencies_ms)) if step_latencies_ms else 0.0
    p95_infer_ms = float(np.percentile(step_latencies_ms, 95)) if step_latencies_ms else 0.0
    inference_hz = (1000.0 / mean_infer_ms) if mean_infer_ms > 0.0 else None
    reasons = Counter(str(ep["terminal_reason"] or "unknown") for ep in episodes)

    return {
        "policy": getattr(policy, "name", policy.__class__.__name__),
        "seeds": list(seeds),
        "episodes": len(episodes),
        "success_rate": successes / len(episodes),
        "success_rate_wilson_95": wilson_interval(successes, len(episodes)),
        "mean_episode_return": fmean(returns),
        "std_episode_return": pstdev(returns) if len(returns) > 1 else 0.0,
        "mean_episode_length": fmean(lengths),
        "invalid_action_rate": (total_invalid_actions / total_steps) if total_steps > 0 else 0.0,
        "mean_inference_latency_ms": round(mean_infer_ms, 4),
        "p95_inference_latency_ms": round(p95_infer_ms, 4),
        "inference_hz": round(inference_hz, 2) if inference_hz is not None else None,
        "terminal_reasons": dict(sorted(reasons.items())),
        "action_counts": dict(sorted(action_counts.items())),
        "wait_rate": action_counts["wait"] / max(1, total_steps),
        "exported_trajectories": str(export_trajectories_path) if export_trajectories_path is not None else None,
        "episode_results": episodes,
    }
