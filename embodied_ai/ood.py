"""Automated Out-of-Distribution (OOD) shift evaluation matrix."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evaluator import evaluate_policy
from .observation_encoder import ObservationEncoder
from .paths import ROOT


@dataclass(frozen=True)
class OODCondition:
    """One labeled shift condition (generator config + observation mode)."""

    name: str
    axis: str
    observation_mode: str
    generator_config: dict[str, Any] | None = None


def default_ood_conditions() -> list[OODCondition]:
    """Standard 4-axis OOD matrix using checked-in generator configs."""
    two_room = json.loads((ROOT / "configs" / "generator" / "two-room-v1.json").read_text(encoding="utf-8"))
    three_room = json.loads((ROOT / "configs" / "generator" / "three-room-v1.json").read_text(encoding="utf-8"))
    fire_hazard = json.loads((ROOT / "configs" / "generator" / "fire-hazard-v1.json").read_text(encoding="utf-8"))
    return [
        OODCondition("in_distribution", "baseline", "normal", two_room),
        OODCondition("topology_three_room", "topology_shift", "normal", three_room),
        OODCondition("hazard_fire", "hazard_shift", "normal", fire_hazard),
        OODCondition("sensor_noisy", "sensor_shift", "noisy", two_room),
        OODCondition("sensor_minimal", "sensor_shift", "minimal", two_room),
    ]


def render_ood_markdown(report: dict[str, Any]) -> str:
    """Render an OOD shift matrix report as a clean Markdown table."""
    lines = [
        f"# OOD Generalization Matrix: `{report['policy']}`",
        "",
        f"- **Seeds**: `{len(report['seeds'])}` (`{report['seeds'][0]}..{report['seeds'][-1]}`)",
        "",
        "| Condition | Axis | Obs Mode | Success Rate | Δ Success | Mean Return | Δ Return | Invalid Rate | Hz |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cond in report["conditions"]:
        hz = f"{cond['inference_hz']:.1f}" if cond.get("inference_hz") is not None else "n/a"
        lines.append(
            f"| `{cond['name']}` | `{cond['axis']}` | `{cond['observation_mode']}` | "
            f"{cond['success_rate']:.3f} | {cond['delta_success_rate']:+.3f} | "
            f"{cond['mean_episode_return']:.2f} | {cond['delta_mean_return']:+.2f} | "
            f"{cond['invalid_action_rate']:.3f} | {hz} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_ood_matrix(
    environment_factory: Callable[[str], Any],
    policy: Any,
    seeds: list[int],
    *,
    conditions: list[OODCondition] | None = None,
    max_steps: int = 128,
    encoder: ObservationEncoder | None = None,
    num_frames: int = 1,
    use_slam_memory: bool = False,
    slam_radius: int = 5,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one frozen policy across all OOD shift conditions and compute deltas vs baseline."""
    active_conditions = conditions if conditions is not None else default_ood_conditions()
    if not active_conditions:
        raise ValueError("OOD matrix requires at least one condition")

    rows: list[dict[str, Any]] = []
    for cond in active_conditions:
        def _reset_opts(
            seed: int,
            cfg: dict[str, Any] | None = cond.generator_config,
            obs_mode: str = cond.observation_mode,
        ) -> dict[str, Any]:
            world: dict[str, Any] = {"seed": seed}
            if cfg is not None:
                world["config"] = dict(cfg)
            return {"generated_world": world, "observation_mode": obs_mode}

        def _make_env(mode: str = cond.observation_mode) -> Any:
            return environment_factory(mode)

        res = evaluate_policy(
            _make_env,
            policy,
            seeds,
            max_steps=max_steps,
            encoder=encoder,
            num_frames=num_frames,
            use_slam_memory=use_slam_memory,
            slam_radius=slam_radius,
            reset_options_for_seed=_reset_opts,
        )
        rows.append(
            {
                "name": cond.name,
                "axis": cond.axis,
                "observation_mode": cond.observation_mode,
                "success_rate": res["success_rate"],
                "mean_episode_return": res["mean_episode_return"],
                "mean_episode_length": res["mean_episode_length"],
                "invalid_action_rate": res["invalid_action_rate"],
                "mean_inference_latency_ms": res["mean_inference_latency_ms"],
                "inference_hz": res["inference_hz"],
            }
        )

    base_success = rows[0]["success_rate"]
    base_return = rows[0]["mean_episode_return"]
    for row in rows:
        row["delta_success_rate"] = round(row["success_rate"] - base_success, 4)
        row["delta_mean_return"] = round(row["mean_episode_return"] - base_return, 4)

    report: dict[str, Any] = {
        "report_version": 1,
        "policy": getattr(policy, "name", policy.__class__.__name__),
        "seeds": list(seeds),
        "conditions": rows,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "ood_matrix.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (output_dir / "ood_matrix.md").write_text(render_ood_markdown(report), encoding="utf-8")
    return report
