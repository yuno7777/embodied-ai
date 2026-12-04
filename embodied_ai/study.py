"""Multi-seed RL study runner with IQM, IQR, deterministic bootstrap 95% CIs, and Markdown tables."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .dqn import DuelingDQNConfig, DuelingDQNPolicy, train_dueling_dqn
from .evaluator import evaluate_policy
from .experiment_config import TrainingExperimentConfig, snapshot_training_config
from .learning import (
    MLPQConfig,
    MLPQPolicy,
    TabularQConfig,
    TabularQPolicy,
    train_mlp_q,
    train_tabular_q,
)
from .logging_utils import JsonlMetricLogger
from .observation_encoder import ObservationEncoder, ObservationEncoderConfig
from .ppo import MaskedPPOConfig, MaskedPPOPolicy, train_masked_ppo
from .slam_memory import EgocentricSLAMConfig, EgocentricSLAMMemory


def interquartile_mean(values: list[float]) -> float:
    """Compute Interquartile Mean (IQM) — standard RLiable aggregate metric."""
    if not values:
        raise ValueError("interquartile_mean requires at least one value")
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = arr.size
    if n < 4:
        return float(np.mean(arr))
    low = n // 4
    high = n - low
    return float(np.mean(arr[low:high]))


def bootstrap_ci(
    values: list[float],
    *,
    num_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap confidence interval for the sample mean."""
    if not values:
        raise ValueError("bootstrap_ci requires at least one value")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1:
        val = float(arr[0])
        return (val, val)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(num_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def summarize_metric_distribution(values: list[float], *, seed: int = 0) -> dict[str, float]:
    """Return mean, std, median, IQR, IQM, and deterministic 95% bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    ci_lo, ci_hi = bootstrap_ci(values, seed=seed)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "median": round(float(q50), 4),
        "iqr": round(float(q75 - q25), 4),
        "iqm": round(interquartile_mean(values), 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
    }


def render_study_markdown(report: dict[str, Any]) -> str:
    """Render a multi-seed study report as a publication-ready Markdown table."""
    agg = report["aggregates"]
    lines = [
        f"# Multi-Seed Study: `{report['algorithm']}` (`{report['experiment_name']}`)",
        "",
        f"- **Training seeds**: `{report['train_policy_seeds']}` ({report['episodes_per_seed']} episodes each)",
        f"- **Held-out eval seeds**: `{len(report['eval_seeds'])}` seeds (`{report['eval_seeds'][0]}..{report['eval_seeds'][-1]}`)",
        f"- **Observation mode**: `{report['observation_mode']}` | **SLAM memory**: `{report['use_slam_memory']}`",
        "",
        "| Metric | Mean | Std | IQM | IQR | 95% Bootstrap CI |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for metric_name in ("success_rate", "mean_episode_return", "mean_episode_length", "invalid_action_rate", "inference_hz"):
        if metric_name not in agg:
            continue
        m = agg[metric_name]
        lines.append(
            f"| `{metric_name}` | {m['mean']:.4f} | {m['std']:.4f} | {m['iqm']:.4f} | {m['iqr']:.4f} | [{m['ci95_low']:.4f}, {m['ci95_high']:.4f}] |"
        )
    lines.append("")
    return "\n".join(lines)


def render_learning_curve_svg(report: dict[str, Any], output_path: Path, *, metric: str = "mean_episode_return") -> Path:
    """Render a standalone SVG learning curve with mean/IQM line and shaded 95% CI band."""
    curve = report.get("learning_curve", [])
    if not isinstance(curve, list) or not curve:
        raise ValueError("study report contains no learning_curve milestones")
    width, height = 640, 320
    pad_l, pad_r, pad_t, pad_b = 64, 24, 36, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [float(pt["episodes_completed"]) for pt in curve]
    means = [float(pt[metric]["mean"]) for pt in curve]
    iqms = [float(pt[metric]["iqm"]) for pt in curve]
    lows = [float(pt[metric]["ci95_low"]) for pt in curve]
    highs = [float(pt[metric]["ci95_high"]) for pt in curve]

    min_x, max_x = min(xs), max(xs)
    if max_x == min_x:
        max_x = min_x + 1.0
    min_y = min(min(lows), min(means), min(iqms))
    max_y = max(max(highs), max(means), max(iqms))
    if max_y - min_y < 1e-6:
        min_y -= 1.0
        max_y += 1.0

    def sx(x: float) -> float:
        return pad_l + ((x - min_x) / (max_x - min_x)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - min_y) / (max_y - min_y)) * plot_h

    band_pts = " ".join(
        [f"{sx(x):.1f},{sy(hi):.1f}" for x, hi in zip(xs, highs, strict=True)]
        + [f"{sx(x):.1f},{sy(lo):.1f}" for x, lo in reversed(list(zip(xs, lows, strict=True)))]
    )
    mean_pts = " ".join(f"{sx(x):.1f},{sy(m):.1f}" for x, m in zip(xs, means, strict=True))
    iqm_pts = " ".join(f"{sx(x):.1f},{sy(q):.1f}" for x, q in zip(xs, iqms, strict=True))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="22" fill="#f8fafc" font-family="sans-serif" font-size="13" font-weight="600">{report["algorithm"]} — {metric} (Mean, IQM, 95% CI)</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#1e293b" stroke="#334155"/>',
        f'<polygon points="{band_pts}" fill="#38bdf8" fill-opacity="0.22"/>',
        f'<polyline points="{mean_pts}" fill="none" stroke="#38bdf8" stroke-width="2.5"/>',
        f'<polyline points="{iqm_pts}" fill="none" stroke="#a855f7" stroke-width="2" stroke-dasharray="5,3"/>',
        f'<text x="{pad_l - 6}" y="{pad_t + 10}" text-anchor="end" fill="#94a3b8" font-family="monospace" font-size="10">{max_y:.1f}</text>',
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h}" text-anchor="end" fill="#94a3b8" font-family="monospace" font-size="10">{min_y:.1f}</text>',
        f'<text x="{pad_l}" y="{height - 14}" fill="#94a3b8" font-family="monospace" font-size="10">ep {int(min_x)}</text>',
        f'<text x="{width - pad_r}" y="{height - 14}" text-anchor="end" fill="#94a3b8" font-family="monospace" font-size="10">ep {int(max_x)}</text>',
        "</svg>\n",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(svg), encoding="utf-8")
    return output_path


def run_multi_seed_study(
    environment_factory: Callable[[], Any],
    config: TrainingExperimentConfig,
    *,
    train_policy_seeds: list[int],
    eval_seeds: list[int],
    output_dir: Path,
    eval_checkpoints: int = 1,
    reset_options_for_seed: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run M independent training seeds and evaluate frozen policies (with optional learning-curve checkpoints)."""
    if not train_policy_seeds or not eval_seeds:
        raise ValueError("study requires non-empty train_policy_seeds and eval_seeds")
    if eval_checkpoints < 1:
        raise ValueError("eval_checkpoints must be >= 1")

    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_training_config(config, output_dir, "study.config.snapshot.json")
    encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=config.grid_radius))
    slam_dim = (
        EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=config.slam_radius)).feature_dim
        if config.use_slam_memory
        else 0
    )
    obs_dim = (encoder.feature_dim + slam_dim) * config.num_frames
    train_env_seeds = list(range(config.seed_start, config.seed_start + config.episodes))

    per_seed_runs: list[dict[str, Any]] = []
    chunk_count = min(eval_checkpoints, config.episodes)
    chunk_size = max(1, (config.episodes + chunk_count - 1) // chunk_count)
    seed_chunks = [train_env_seeds[i : i + chunk_size] for i in range(0, len(train_env_seeds), chunk_size)]
    milestone_evals: dict[int, list[dict[str, Any]]] = {}

    with JsonlMetricLogger(output_dir / "study_metrics.jsonl") as logger:
        for run_idx, policy_seed in enumerate(train_policy_seeds):
            policy: Any
            train_stats: dict[str, float] = {}
            train_eps: list[dict[str, Any]] = []
            if config.algorithm == "tabular_q":
                policy = TabularQPolicy(
                    TabularQConfig(config.learning_rate, config.discount, config.epsilon_start),
                    seed=policy_seed,
                )
            elif config.algorithm == "mlp_q":
                policy = MLPQPolicy(
                    MLPQConfig(
                        obs_dim=encoder.feature_dim * config.num_frames,
                        hidden_dim=config.hidden_dim,
                        learning_rate=config.learning_rate,
                        discount=config.discount,
                        epsilon_start=config.epsilon_start,
                        epsilon_end=config.epsilon_end,
                        epsilon_decay_steps=config.epsilon_decay_steps,
                        target_update_tau=config.target_update_tau,
                        max_grad_norm=config.max_grad_norm,
                    ),
                    seed=policy_seed,
                )
            elif config.algorithm == "dueling_dqn":
                policy = DuelingDQNPolicy(
                    DuelingDQNConfig(
                        obs_dim=obs_dim,
                        hidden_dim=config.hidden_dim,
                        learning_rate=config.learning_rate,
                        discount=config.discount,
                        epsilon_start=config.epsilon_start,
                        epsilon_end=config.epsilon_end,
                        epsilon_decay_steps=config.epsilon_decay_steps,
                        target_update_tau=config.target_update_tau,
                        max_grad_norm=config.max_grad_norm,
                        double_dqn=config.double_dqn,
                        dueling=config.dueling,
                        noisy_net=config.noisy_net,
                    ),
                    seed=policy_seed,
                )
            else:
                policy = MaskedPPOPolicy(
                    MaskedPPOConfig(
                        obs_dim=obs_dim,
                        hidden_dim=config.hidden_dim,
                        learning_rate=config.learning_rate,
                        discount=config.discount,
                        gae_lambda=config.gae_lambda,
                        clip_eps=config.clip_eps,
                        value_coef=config.value_coef,
                        entropy_coef=config.entropy_coef,
                        max_grad_norm=config.max_grad_norm,
                        rollout_steps=config.rollout_steps,
                        update_epochs=config.update_epochs,
                        minibatch_size=config.minibatch_size,
                    ),
                    seed=policy_seed,
                )

            episodes_done = 0
            eval_report: dict[str, Any] = {}
            for chunk in seed_chunks:
                if config.algorithm == "tabular_q":
                    chunk_eps = train_tabular_q(
                        environment_factory,
                        policy,
                        chunk,
                        max_steps=config.max_steps,
                        reset_options_for_seed=reset_options_for_seed,
                    )
                elif config.algorithm == "mlp_q":
                    chunk_eps, train_stats = train_mlp_q(
                        environment_factory,
                        policy,
                        chunk,
                        encoder=encoder,
                        num_frames=config.num_frames,
                        replay_capacity=config.replay_capacity,
                        batch_size=config.batch_size,
                        warmup_steps=config.warmup_steps,
                        max_steps=config.max_steps,
                        reward_scale=config.reward_scale,
                        reward_clip=config.reward_clip,
                        reset_options_for_seed=reset_options_for_seed,
                    )
                elif config.algorithm == "dueling_dqn":
                    chunk_eps, train_stats = train_dueling_dqn(
                        environment_factory,
                        policy,
                        chunk,
                        encoder=encoder,
                        num_frames=config.num_frames,
                        use_slam_memory=config.use_slam_memory,
                        slam_radius=config.slam_radius,
                        replay_capacity=config.replay_capacity,
                        batch_size=config.batch_size,
                        warmup_steps=config.warmup_steps,
                        max_steps=config.max_steps,
                        reward_scale=config.reward_scale,
                        reward_clip=config.reward_clip,
                        per_alpha=config.per_alpha,
                        per_beta_start=config.per_beta_start,
                        per_beta_end=config.per_beta_end,
                        n_step=config.n_step,
                        intrinsic_reward_coef=config.intrinsic_reward_coef,
                        reset_options_for_seed=reset_options_for_seed,
                    )
                else:
                    chunk_eps, train_stats = train_masked_ppo(
                        environment_factory,
                        policy,
                        chunk,
                        encoder=encoder,
                        num_frames=config.num_frames,
                        use_slam_memory=config.use_slam_memory,
                        slam_radius=config.slam_radius,
                        max_steps=config.max_steps,
                        reward_scale=config.reward_scale,
                        reward_clip=config.reward_clip,
                        intrinsic_reward_coef=config.intrinsic_reward_coef,
                        reset_options_for_seed=reset_options_for_seed,
                    )
                train_eps.extend(chunk_eps)
                episodes_done += len(chunk)
                eval_report = evaluate_policy(
                    environment_factory,
                    policy,
                    eval_seeds,
                    max_steps=config.max_steps,
                    encoder=encoder if config.algorithm != "tabular_q" else None,
                    num_frames=config.num_frames,
                    use_slam_memory=config.use_slam_memory if config.algorithm in {"dueling_dqn", "masked_ppo"} else False,
                    slam_radius=config.slam_radius,
                    reset_options_for_seed=reset_options_for_seed,
                )
                milestone_evals.setdefault(episodes_done, []).append(eval_report)

            run_entry = {
                "policy_seed": policy_seed,
                "train_mean_reward": sum(float(ep["total_reward"]) for ep in train_eps) / len(train_eps),
                "train_stats": train_stats,
                "eval_summary": {
                    k: eval_report[k]
                    for k in (
                        "success_rate",
                        "mean_episode_return",
                        "std_episode_return",
                        "mean_episode_length",
                        "invalid_action_rate",
                        "mean_inference_latency_ms",
                        "inference_hz",
                    )
                },
            }
            per_seed_runs.append(run_entry)
            logger.log(
                {
                    "policy_seed": policy_seed,
                    "success_rate": float(eval_report["success_rate"]),
                    "mean_episode_return": float(eval_report["mean_episode_return"]),
                    "invalid_action_rate": float(eval_report["invalid_action_rate"]),
                },
                step=run_idx,
            )

    aggregates: dict[str, dict[str, float]] = {}
    for key in ("success_rate", "mean_episode_return", "mean_episode_length", "invalid_action_rate", "inference_hz"):
        vals = [
            float(run["eval_summary"][key])
            for run in per_seed_runs
            if isinstance(run["eval_summary"].get(key), (int, float))
        ]
        if vals:
            aggregates[key] = summarize_metric_distribution(vals, seed=0)

    learning_curve = [
        {
            "episodes_completed": ep_count,
            "success_rate": summarize_metric_distribution([float(r["success_rate"]) for r in reports], seed=0),
            "mean_episode_return": summarize_metric_distribution(
                [float(r["mean_episode_return"]) for r in reports], seed=0
            ),
        }
        for ep_count, reports in sorted(milestone_evals.items())
    ]

    report: dict[str, Any] = {
        "report_version": 1,
        "experiment_name": config.experiment_name,
        "algorithm": config.algorithm,
        "observation_mode": config.observation_mode,
        "use_slam_memory": config.use_slam_memory,
        "config_snapshot": str(snapshot_path),
        "config_fingerprint": config.fingerprint(),
        "train_policy_seeds": list(train_policy_seeds),
        "episodes_per_seed": config.episodes,
        "eval_seeds": list(eval_seeds),
        "aggregates": aggregates,
        "learning_curve": learning_curve,
        "per_seed_runs": per_seed_runs,
    }
    (output_dir / "study_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "study_table.md").write_text(render_study_markdown(report), encoding="utf-8")
    if learning_curve:
        render_learning_curve_svg(report, output_dir / "learning_curve.svg")
    return report
