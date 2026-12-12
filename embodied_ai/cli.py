from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import check_reproducibility, filter_trajectory, load_jsonl, summarize_trajectory, verify_replay
from .benchmark import (
    GeneralizationPlan,
    SeedPartition,
    audit_generalization_report,
    benchmark_parallel_scaling,
    benchmark_remote,
    compare_benchmarks,
    compare_generalization_reports,
    evaluate_generalization_remote,
    generated_hazard_kinds,
    generated_mechanics_signature,
    generated_room_count,
    generated_world_validation,
    generator_config_fingerprint,
    summarize_generalization,
)
from .datasets import export_csv, export_jsonl, export_parquet, summarize_world_model_dataset
from .dqn import DuelingDQNConfig, DuelingDQNPolicy, train_dueling_dqn
from .environment import EmbodiedEnv, EmbodiedEnvConfig
from .evaluator import evaluate_policy
from .experiment_config import load_training_config, snapshot_training_config
from .experiments import ExperimentManifest, audit_experiment_manifest, load_experiment_manifest, reconcile_manifest_provenance
from .hierarchical import HierarchicalController
from .learning import (
    MLPQConfig,
    MLPQPolicy,
    TabularQConfig,
    TabularQPolicy,
    checkpoint_fingerprint,
    evaluate_tabular_partitions,
    evaluate_tabular_q,
    train_mlp_q,
    train_tabular_q,
)
from .observation_encoder import ObservationEncoder, ObservationEncoderConfig
from .offline_rl import (
    BehaviorCloningPolicy,
    DecisionTransformerPolicy,
    IQLPolicy,
    train_decision_transformer,
    train_iql,
)
from .ood import run_ood_matrix
from .paths import ROOT
from .ppo import MaskedPPOConfig, MaskedPPOPolicy, train_masked_ppo
from .providers import CautiousProvider, ExplorerProvider, GeminiProvider, MockReasoningProvider, RandomValidProvider, ScriptedProvider
from .registry import ExperimentIndexDB, list_experiments, prune_old_runs
from .rollout_renderer import render_replay_to_animated_svg, render_replay_to_svg
from .runner import run_remote
from .schemas import RewardConfig
from .slam_memory import EgocentricSLAMConfig, EgocentricSLAMMemory
from .study import run_multi_seed_study
from .world_model import LinearWorldModel, MPCWorldModelPlanner


def provider_for(name: str, seed: int, model: str | None = None):
    def _build_mpc():
        enc = ObservationEncoder(ObservationEncoderConfig())
        return MPCWorldModelPlanner(LinearWorldModel(obs_dim=enc.feature_dim), encoder=enc, seed=seed)

    providers = {
        "scripted": ScriptedProvider,
        "mock_reasoning": MockReasoningProvider,
        "random_valid": lambda: RandomValidProvider(seed),
        "cautious": CautiousProvider,
        "explorer": ExplorerProvider,
        "hierarchical": lambda: HierarchicalController(CautiousProvider()),
        "mpc": _build_mpc,
        "gemini": lambda: GeminiProvider(model=model),
    }
    try:
        return providers[name]()
    except KeyError as error:
        raise ValueError(f"Unknown provider: {name}") from error


def _evaluation_policy(args: argparse.Namespace) -> tuple[object, ObservationEncoder | None]:
    """Parse checkpoint arrays once for both policy evaluation and OOD runs."""
    if args.checkpoint is None:
        return provider_for(args.provider, args.seed_start), None
    payload = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a JSON object")
    algorithm = payload.get("algorithm")
    if algorithm is None:
        return TabularQPolicy.from_checkpoint(payload), None
    loaders = {
        policy.name: policy.from_checkpoint
        for policy in (MLPQPolicy, DuelingDQNPolicy, MaskedPPOPolicy, BehaviorCloningPolicy, IQLPolicy, DecisionTransformerPolicy)
    }
    if not isinstance(algorithm, str) or algorithm not in loaders:
        raise ValueError(f"unsupported checkpoint algorithm: {algorithm}")
    return loaders[algorithm](payload), ObservationEncoder(ObservationEncoderConfig(grid_radius=args.grid_radius))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    provider_choices = ["scripted", "mock_reasoning", "random_valid", "cautious", "explorer", "hierarchical", "mpc", "gemini"]
    obs_mode_choices = ["minimal", "normal", "rich", "oracle", "noisy", "directional_fov", "delayed"]
    a = sub.add_parser("run")
    source = a.add_mutually_exclusive_group()
    source.add_argument("--scenario", default=None)
    source.add_argument("--generated-world-seed", type=int)
    a.add_argument("--generator-config", type=Path)
    a.add_argument("--reward-config", type=Path, help="JSON file containing a complete authoritative reward profile.")
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--provider", choices=provider_choices, default="scripted")
    a.add_argument("--model")
    a.add_argument("--max-steps", type=int)
    a.add_argument("--max-wall-seconds", type=float)
    a.add_argument("--max-total-tokens", type=int)
    resume = a.add_mutually_exclusive_group()
    resume.add_argument("--resume-run-id")
    resume.add_argument("--restore-replay-id")
    a.add_argument("--observation-mode", choices=obs_mode_choices, default="normal")
    a.add_argument(
        "--include-research-snapshots",
        action="store_true",
        help="Export privileged before/after snapshots for offline world-model research. Never sends them to the provider.",
    )
    a.add_argument("--output", type=Path)
    a.add_argument("--memory-mode", choices=["none", "recent"], default="recent")
    a.add_argument("--server-url")
    a.add_argument("--memory-window", type=int, default=5, choices=range(1, 101), metavar="1..100")
    a.add_argument(
        "--policy-state-mode",
        choices=["reset", "preserve"],
        default="reset",
        help="Reset policy-local state before this run, or preserve it for an explicitly labeled continual-memory experiment.",
    )
    b = sub.add_parser("benchmark")
    b.add_argument("--scenario", default="survival_room")
    b.add_argument("--provider", choices=provider_choices, default="scripted")
    b.add_argument("--runs", type=int, default=5)
    b.add_argument("--seed-start", type=int, default=1000)
    b.add_argument("--concurrency", type=int, default=1)
    b.add_argument("--output", type=Path, default=ROOT / "data" / "exports")
    b.add_argument("--server-url")
    scale = sub.add_parser("benchmark-scale")
    scale.add_argument("--provider", choices=provider_choices, default="scripted")
    scale.add_argument("--runs", type=int, default=5)
    scale.add_argument("--seed-start", type=int, default=1000)
    scale.add_argument("--workers", default="1,8,32,64")
    scale.add_argument("--output", type=Path, default=ROOT / "data" / "exports" / "parallel-scaling")
    scale.add_argument("--server-url")
    generalize = sub.add_parser("generalize")
    generalize.add_argument("--provider", choices=provider_choices, default="scripted")
    generalize.add_argument("--model", help="Provider model identifier, used by Gemini and persisted in the report.")
    generalize.add_argument("--train-start", type=int, default=0)
    generalize.add_argument("--train-count", type=int, default=5)
    generalize.add_argument("--validation-start", type=int, default=8_000)
    generalize.add_argument("--validation-count", type=int, default=2)
    generalize.add_argument("--test-start", type=int, default=9_000)
    generalize.add_argument("--test-count", type=int, default=2)
    generalize.add_argument("--concurrency", type=int, default=1)
    generalize.add_argument("--observation-mode", choices=obs_mode_choices, default="normal")
    generalize.add_argument("--generator-config", type=Path)
    generalize.add_argument("--train-generator-config", type=Path)
    generalize.add_argument("--validation-generator-config", type=Path)
    generalize.add_argument("--test-generator-config", type=Path)
    generalize.add_argument("--output", type=Path, default=ROOT / "data" / "exports" / "generalization")
    generalize.add_argument("--server-url")
    train_q = sub.add_parser("train-tabular")
    train_q.add_argument("--seed-start", type=int, default=0)
    train_q.add_argument("--episodes", type=int, default=20)
    train_q.add_argument("--max-steps", type=int, default=128)
    train_q.add_argument("--learning-rate", type=float, default=0.2)
    train_q.add_argument("--discount", type=float, default=0.95)
    train_q.add_argument("--epsilon", type=float, default=0.2)
    train_q.add_argument("--observation-mode", choices=obs_mode_choices, default="normal")
    train_q.add_argument("--generator-config", type=Path)
    train_q.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "checkpoints" / "tabular_q.json")
    train_q.add_argument("--server-url")
    eval_q = sub.add_parser("evaluate-tabular")
    eval_q.add_argument("--checkpoint", type=Path, required=True)
    eval_q.add_argument("--seed-start", type=int, default=9000)
    eval_q.add_argument("--episodes", type=int, default=10)
    eval_q.add_argument("--max-steps", type=int, default=128)
    eval_q.add_argument("--observation-mode", choices=obs_mode_choices, default="normal")
    eval_q.add_argument("--generator-config", type=Path)
    eval_q.add_argument("--server-url")
    tabular_generalize = sub.add_parser("generalize-tabular")
    tabular_generalize.add_argument("--train-start", type=int, default=0)
    tabular_generalize.add_argument("--train-count", type=int, default=20)
    tabular_generalize.add_argument("--validation-start", type=int, default=8_000)
    tabular_generalize.add_argument("--validation-count", type=int, default=10)
    tabular_generalize.add_argument("--test-start", type=int, default=9_000)
    tabular_generalize.add_argument("--test-count", type=int, default=10)
    tabular_generalize.add_argument("--max-steps", type=int, default=128)
    tabular_generalize.add_argument("--learning-rate", type=float, default=0.2)
    tabular_generalize.add_argument("--discount", type=float, default=0.95)
    tabular_generalize.add_argument("--epsilon", type=float, default=0.2)
    tabular_generalize.add_argument("--observation-mode", choices=obs_mode_choices, default="normal")
    tabular_generalize.add_argument("--generator-config", type=Path)
    tabular_generalize.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "checkpoints" / "tabular_q_generalization.json")
    tabular_generalize.add_argument("--output", type=Path, default=ROOT / "data" / "exports" / "tabular-generalization")
    tabular_generalize.add_argument("--server-url")
    train_mlp = sub.add_parser("train-mlp")
    train_mlp.add_argument("--config", type=Path, help="JSON experiment config file (e.g., configs/experiments/mlp-q-v1.json).")
    train_mlp.add_argument("--override", action="append", default=[], help="Override config field as key=value (repeatable).")
    train_mlp.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "checkpoints" / "mlp_q.json")
    train_mlp.add_argument("--server-url")
    train_dqn_p = sub.add_parser("train-dqn")
    train_dqn_p.add_argument("--config", type=Path, help="JSON experiment config file (e.g., configs/experiments/dueling-dqn-v1.json).")
    train_dqn_p.add_argument("--override", action="append", default=[], help="Override config field as key=value (repeatable).")
    train_dqn_p.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "checkpoints" / "dueling_dqn.json")
    train_dqn_p.add_argument("--server-url")
    train_ppo_p = sub.add_parser("train-ppo")
    train_ppo_p.add_argument("--config", type=Path, help="JSON experiment config file (e.g., configs/experiments/masked-ppo-v1.json).")
    train_ppo_p.add_argument("--override", action="append", default=[], help="Override config field as key=value (repeatable).")
    train_ppo_p.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "checkpoints" / "masked_ppo.json")
    train_ppo_p.add_argument("--server-url")
    eval_p = sub.add_parser("eval-policy")
    eval_source = eval_p.add_mutually_exclusive_group(required=True)
    eval_source.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to a saved tabular_q, mlp_q, dueling_dqn, masked_ppo, bc, iql, or decision_transformer checkpoint.",
    )
    eval_source.add_argument(
        "--provider", choices=provider_choices, help="Built-in deterministic, planner, hierarchical, or model provider."
    )
    eval_p.add_argument("--seed-start", type=int, default=9000)
    eval_p.add_argument("--episodes", type=int, default=10)
    eval_p.add_argument("--max-steps", type=int, default=128)
    eval_p.add_argument("--observation-mode", choices=obs_mode_choices, default="normal")
    eval_p.add_argument("--grid-radius", type=int, default=3)
    eval_p.add_argument("--num-frames", type=int, default=1)
    eval_p.add_argument("--use-slam-memory", action="store_true")
    eval_p.add_argument("--slam-radius", type=int, default=5)
    eval_p.add_argument("--target-return", type=float, default=50.0, help="Return-to-go prompt used for Decision Transformer checkpoints.")
    eval_p.add_argument("--generator-config", type=Path)
    eval_p.add_argument("--export-trajectories", type=Path)
    eval_p.add_argument("--output", type=Path)
    eval_p.add_argument("--server-url")
    c = sub.add_parser("analyze")
    c.add_argument("--trajectory", type=Path, required=True)
    c.add_argument("--output", type=Path)
    d = sub.add_parser("compare")
    d.add_argument("--left", type=Path, required=True)
    d.add_argument("--right", type=Path, required=True)
    d.add_argument("--output", type=Path)
    generalization_compare = sub.add_parser("compare-generalization")
    generalization_compare.add_argument("--left", type=Path, required=True)
    generalization_compare.add_argument("--right", type=Path, required=True)
    generalization_compare.add_argument("--output", type=Path)
    generalization_audit = sub.add_parser("audit-generalization")
    generalization_audit.add_argument("--report", type=Path, required=True)
    generalization_audit.add_argument("--manifest", type=Path, help="Verify report provenance against an immutable experiment manifest.")
    generalization_audit.add_argument(
        "--checkpoint", type=Path, help="Verify a tabular checkpoint against checkpoint_fingerprint in the report."
    )
    generalization_audit.add_argument("--output", type=Path)
    e = sub.add_parser("filter")
    e.add_argument("--trajectory", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--action-type")
    e.add_argument("--event-type")
    e.add_argument("--valid-only", action="store_true")
    e.add_argument("--csv", action="store_true")
    dataset_audit = sub.add_parser("audit-dataset")
    dataset_audit.add_argument("--trajectory", type=Path, required=True)
    dataset_audit.add_argument("--output", type=Path)
    experiment_audit = sub.add_parser("audit-experiment")
    experiment_audit.add_argument("--manifest", type=Path, required=True)
    experiment_audit.add_argument("--trajectory", type=Path)
    experiment_audit.add_argument("--output", type=Path)
    f = sub.add_parser("verify-replay")
    f.add_argument("--replay", type=Path, required=True)
    g = sub.add_parser("check-reproducibility")
    g.add_argument("--left", type=Path, required=True)
    g.add_argument("--right", type=Path, required=True)
    study_p = sub.add_parser("study")
    study_p.add_argument("--config", type=Path, required=True, help="JSON experiment config file.")
    study_p.add_argument("--override", action="append", default=[])
    study_p.add_argument("--policy-seeds", default="0,1,2", help="Comma-separated training policy seeds.")
    study_p.add_argument("--eval-seed-start", type=int, default=9000)
    study_p.add_argument("--eval-episodes", type=int, default=10)
    study_p.add_argument("--eval-checkpoints", type=int, default=1)
    study_p.add_argument("--reward-config", type=Path)
    study_p.add_argument("--output", type=Path, default=ROOT / "data" / "exports" / "study")
    study_p.add_argument("--server-url")
    render_p = sub.add_parser("render-replay")
    render_p.add_argument("--replay", type=Path, required=True)
    render_p.add_argument("--output", type=Path, required=True)
    render_p.add_argument("--cell-px", type=int, default=32)
    render_p.add_argument("--animated", action="store_true")
    render_p.add_argument("--fps", type=float, default=4.0)
    iql_p = sub.add_parser("train-iql")
    iql_p.add_argument("--trajectory", type=Path, required=True)
    iql_p.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "checkpoints" / "iql.json")
    iql_p.add_argument("--epochs", type=int, default=10)
    iql_p.add_argument("--batch-size", type=int, default=32)
    iql_p.add_argument("--learning-rate", type=float, default=1e-3)
    iql_p.add_argument("--expectile-tau", type=float, default=0.7)
    iql_p.add_argument("--seed", type=int, default=0)
    dt_p = sub.add_parser("train-dt")
    dt_p.add_argument("--trajectory", type=Path, required=True)
    dt_p.add_argument("--checkpoint", type=Path, default=ROOT / "data" / "checkpoints" / "decision_transformer.json")
    dt_p.add_argument("--context-len", type=int, default=4)
    dt_p.add_argument("--embed-dim", type=int, default=32)
    dt_p.add_argument("--epochs", type=int, default=10)
    dt_p.add_argument("--batch-size", type=int, default=16)
    dt_p.add_argument("--learning-rate", type=float, default=2e-3)
    dt_p.add_argument("--seed", type=int, default=0)
    list_exp = sub.add_parser("list-experiments")
    list_exp.add_argument("--root", type=Path, default=ROOT / "data")
    index_exp = sub.add_parser("index-experiments")
    index_exp.add_argument("--root", type=Path, default=ROOT / "data")
    index_exp.add_argument("--db", type=Path, default=ROOT / "data" / "experiment_index.sqlite")
    index_exp.add_argument("--provider")
    index_exp.add_argument("--observation-mode")
    index_exp.add_argument("--algorithm")
    prune_p = sub.add_parser("prune-runs")
    prune_p.add_argument("--runs-dir", type=Path, default=ROOT / "data" / "runs")
    prune_p.add_argument("--keep-latest", type=int, default=20)
    prune_p.add_argument("--apply", action="store_true", help="Actually delete files (default is dry-run).")
    ood_p = sub.add_parser("ood-matrix")
    ood_src = ood_p.add_mutually_exclusive_group(required=True)
    ood_src.add_argument("--checkpoint", type=Path)
    ood_src.add_argument("--provider", choices=provider_choices)
    ood_p.add_argument("--seed-start", type=int, default=9000)
    ood_p.add_argument("--episodes", type=int, default=5)
    ood_p.add_argument("--max-steps", type=int, default=128)
    ood_p.add_argument("--grid-radius", type=int, default=3)
    ood_p.add_argument("--num-frames", type=int, default=1)
    ood_p.add_argument("--use-slam-memory", action="store_true")
    ood_p.add_argument("--slam-radius", type=int, default=5)
    ood_p.add_argument("--output", type=Path, default=ROOT / "data" / "exports" / "ood-matrix")
    ood_p.add_argument("--server-url")
    return p


def main():
    p = _parser()
    args = p.parse_args()
    if args.cmd == "run":
        if not args.server_url:
            p.error("Runs require --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        if args.max_steps is not None and args.max_steps < 1:
            p.error("--max-steps must be positive")
        if args.reward_config and (args.resume_run_id or args.restore_replay_id):
            p.error("--reward-config applies only to new runs; resumed runs retain their original rewards")
        directory = args.output or ROOT / "data" / "runs"
        try:
            generator_config = json.loads(args.generator_config.read_text(encoding="utf-8")) if args.generator_config else None
            reward_config = json.loads(args.reward_config.read_text(encoding="utf-8")) if args.reward_config else None
        except (OSError, json.JSONDecodeError) as error:
            p.error(str(error))
        if generator_config is not None and not isinstance(generator_config, dict):
            p.error("--generator-config must contain a JSON object")
        if args.reward_config and not isinstance(reward_config, dict):
            p.error("--reward-config must contain a JSON object")
        if reward_config is not None:
            try:
                reward_config = RewardConfig.model_validate(reward_config).model_dump(mode="json", exclude_unset=True)
            except ValueError as error:
                p.error(f"--reward-config is invalid: {error}")
        if generator_config is not None and args.generated_world_seed is None:
            p.error("--generator-config requires --generated-world-seed")
        generated_world = (
            {"seed": args.generated_world_seed, **({"config": generator_config} if generator_config is not None else {})}
            if args.generated_world_seed is not None
            else None
        )
        scenario_id = args.scenario or (None if generated_world else "survival_room")
        manifest = ExperimentManifest(
            scenario_id=scenario_id or "procedural",
            seed=args.seed,
            provider=args.provider,
            model=args.model,
            observation_mode=args.observation_mode,
            memory_mode=args.memory_mode,
            memory_window=args.memory_window,
            max_steps=args.max_steps,
            max_wall_seconds=args.max_wall_seconds,
            max_total_tokens=args.max_total_tokens,
            generator_version=1 if generated_world else None,
            generated_world=generated_world,
            reward_config=reward_config,
            agent_config={"include_research_snapshots": args.include_research_snapshots, "policy_state_mode": args.policy_state_mode},
        )
        result = run_remote(
            provider_for(args.provider, args.seed, args.model),
            args.seed,
            args.server_url,
            args.memory_mode,
            args.max_steps,
            args.observation_mode,
            max_wall_seconds=args.max_wall_seconds,
            max_total_tokens=args.max_total_tokens,
            resume_run_id=args.resume_run_id,
            restore_replay_id=args.restore_replay_id,
            memory_window=args.memory_window,
            scenario_id=scenario_id,
            generated_world=generated_world,
            reward_config=reward_config,
            experiment_id=manifest.experiment_id,
            include_research_snapshots=args.include_research_snapshots,
            policy_state_mode=args.policy_state_mode,
        )
        if result.provenance is not None:
            manifest = reconcile_manifest_provenance(manifest, result.provenance)
        elif result.world_manifest is not None:
            manifest = manifest.model_copy(update={"generated_world": result.world_manifest})
        manifest_path = manifest.persist(directory)
        jsonl = export_jsonl(result.records, directory / f"{result.run_id}.trajectory.jsonl")
        export_parquet(
            [
                {
                    **record,
                    "observation": json.dumps(record["observation"]),
                    "next_observation": json.dumps(record.get("next_observation")),
                    "research_snapshot": json.dumps(record.get("research_snapshot")),
                    "next_research_snapshot": json.dumps(record.get("next_research_snapshot")),
                    "agent_context": json.dumps(record["agent_context"]),
                    "agent_metadata": json.dumps(record.get("agent_metadata")),
                    "events": json.dumps(record["events"]),
                    "chosen_action": json.dumps(record["chosen_action"]),
                    "metrics": json.dumps(record["metrics"]),
                }
                for record in result.records
            ],
            directory / f"{result.run_id}.parquet",
        )
        print(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "experiment_id": manifest.experiment_id,
                    "experiment_manifest": str(manifest_path),
                    "outcome": result.terminal_reason,
                    "stop_detail": result.stop_detail,
                    "steps": result.steps,
                    "events": sum(len(record["events"]) for record in result.records),
                    "jsonl": str(jsonl),
                }
            )
        )
    elif args.cmd == "benchmark":
        if not args.server_url:
            p.error("Benchmarks require --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        print(
            json.dumps(
                benchmark_remote(args.runs, args.seed_start, args.output, args.server_url, args.provider, args.concurrency), indent=2
            )
        )
    elif args.cmd == "benchmark-scale":
        if not args.server_url:
            p.error("Parallel benchmarks require --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            workers = tuple(int(value) for value in args.workers.split(",") if value.strip())
            report = benchmark_parallel_scaling(args.runs, args.seed_start, args.output, args.server_url, args.provider, workers)
        except ValueError as error:
            p.error(str(error))
        print(json.dumps(report, indent=2))
    elif args.cmd == "generalize":
        if not args.server_url:
            p.error(
                "Generalization evaluations require --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first."
            )
        try:
            plan = GeneralizationPlan(
                SeedPartition.from_range("train", args.train_start, args.train_start + args.train_count),
                SeedPartition.from_range("validation", args.validation_start, args.validation_start + args.validation_count),
                SeedPartition.from_range("test", args.test_start, args.test_start + args.test_count),
            )
            generator_config = json.loads(args.generator_config.read_text(encoding="utf-8")) if args.generator_config else None
            if generator_config is not None and not isinstance(generator_config, dict):
                raise ValueError("--generator-config must contain a JSON object")
            partition_paths = {
                "train": args.train_generator_config,
                "validation": args.validation_generator_config,
                "test": args.test_generator_config,
            }
            if args.generator_config and any(partition_paths.values()):
                raise ValueError("--generator-config cannot be combined with per-partition generator configs")
            if any(partition_paths.values()) and not all(partition_paths.values()):
                raise ValueError("provide train, validation, and test generator configs together")
            partition_configs = (
                {name: json.loads(path.read_text(encoding="utf-8")) for name, path in partition_paths.items()}
                if all(partition_paths.values())
                else None
            )
            if partition_configs is not None and any(not isinstance(config, dict) for config in partition_configs.values()):
                raise ValueError("per-partition generator configs must contain JSON objects")
            kwargs = {}
            if generator_config is not None:
                kwargs["generator_config"] = generator_config
            if partition_configs is not None:
                kwargs["generator_configs_by_partition"] = partition_configs
            if args.observation_mode != "normal":
                kwargs["observation_mode"] = args.observation_mode
            report = evaluate_generalization_remote(
                plan, args.output, args.server_url, args.provider, args.concurrency, model=args.model, **kwargs
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        print(json.dumps(report, indent=2))
    elif args.cmd == "train-tabular":
        if not args.server_url:
            p.error("Tabular training requires --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            generator_config = json.loads(args.generator_config.read_text(encoding="utf-8")) if args.generator_config else None
            if generator_config is not None and not isinstance(generator_config, dict):
                raise ValueError("--generator-config must contain a JSON object")
            policy = TabularQPolicy(TabularQConfig(args.learning_rate, args.discount, args.epsilon))
            seeds = list(range(args.seed_start, args.seed_start + args.episodes))
            episodes = train_tabular_q(
                lambda: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=args.observation_mode)),
                policy,
                seeds,
                args.max_steps,
                lambda seed: {"generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}},
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        checkpoint = policy.save(args.checkpoint)
        checkpoint_hash = checkpoint_fingerprint(checkpoint)
        manifest = ExperimentManifest(
            scenario_id="procedural",
            seed=args.seed_start,
            provider="tabular_q",
            observation_mode=args.observation_mode,
            memory_mode="none",
            memory_window=1,
            max_steps=args.max_steps,
            generator_version=1,
            generated_world={"config": generator_config} if generator_config is not None else {},
            agent_config={
                "algorithm": "tabular_q",
                "checkpoint": str(checkpoint),
                "checkpoint_fingerprint": checkpoint_hash,
                "episodes": args.episodes,
                "learning_rate": args.learning_rate,
                "discount": args.discount,
                "epsilon": args.epsilon,
                "phase": "train",
            },
        )
        manifest_path = manifest.persist(checkpoint.parent)
        print(
            json.dumps(
                {
                    "policy": "tabular_q",
                    "observation_mode": args.observation_mode,
                    "episodes": len(episodes),
                    "checkpoint": str(checkpoint),
                    "checkpoint_fingerprint": checkpoint_hash,
                    "experiment_manifest": str(manifest_path),
                    "mean_reward": sum(item["total_reward"] for item in episodes) / len(episodes),
                    "terminal_reasons": {
                        reason: sum(item["terminal_reason"] == reason for item in episodes)
                        for reason in sorted({item["terminal_reason"] for item in episodes})
                    },
                },
                indent=2,
            )
        )
    elif args.cmd == "evaluate-tabular":
        if not args.server_url:
            p.error("Tabular evaluation requires --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            generator_config = json.loads(args.generator_config.read_text(encoding="utf-8")) if args.generator_config else None
            if generator_config is not None and not isinstance(generator_config, dict):
                raise ValueError("--generator-config must contain a JSON object")
            policy = TabularQPolicy.load(args.checkpoint)
            checkpoint_hash = checkpoint_fingerprint(args.checkpoint)
            seeds = list(range(args.seed_start, args.seed_start + args.episodes))
            episodes = evaluate_tabular_q(
                lambda: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=args.observation_mode)),
                policy,
                seeds,
                args.max_steps,
                lambda seed: {"generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}},
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        manifest = ExperimentManifest(
            scenario_id="procedural",
            seed=args.seed_start,
            provider="tabular_q",
            observation_mode=args.observation_mode,
            memory_mode="none",
            memory_window=1,
            max_steps=args.max_steps,
            generator_version=1,
            generated_world={"config": generator_config} if generator_config is not None else {},
            agent_config={
                "algorithm": "tabular_q",
                "checkpoint": str(args.checkpoint),
                "checkpoint_fingerprint": checkpoint_hash,
                "episodes": args.episodes,
                "phase": "evaluate",
            },
        )
        manifest_path = manifest.persist(args.checkpoint.parent)
        print(
            json.dumps(
                {
                    "policy": "tabular_q",
                    "observation_mode": args.observation_mode,
                    "checkpoint": str(args.checkpoint),
                    "checkpoint_fingerprint": checkpoint_hash,
                    "experiment_manifest": str(manifest_path),
                    "episodes": episodes,
                    "success_rate": sum(item["terminal_reason"] == "escaped" for item in episodes) / len(episodes),
                    "mean_reward": sum(item["total_reward"] for item in episodes) / len(episodes),
                },
                indent=2,
            )
        )
    elif args.cmd == "generalize-tabular":
        if not args.server_url:
            p.error("Tabular generalization requires --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            generator_config = json.loads(args.generator_config.read_text(encoding="utf-8")) if args.generator_config else None
            if generator_config is not None and not isinstance(generator_config, dict):
                raise ValueError("--generator-config must contain a JSON object")
            partitions = {
                "train": list(range(args.train_start, args.train_start + args.train_count)),
                "validation": list(range(args.validation_start, args.validation_start + args.validation_count)),
                "test": list(range(args.test_start, args.test_start + args.test_count)),
            }
            policy = TabularQPolicy(TabularQConfig(args.learning_rate, args.discount, args.epsilon))
            factory = lambda: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=args.observation_mode))
            options = lambda _partition, seed: {
                "generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}
            }
            train_tabular_q(factory, policy, partitions["train"], args.max_steps, lambda seed: options("train", seed))
            evaluated = evaluate_tabular_partitions(factory, policy, partitions, args.max_steps, options)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        checkpoint = policy.save(args.checkpoint)
        checkpoint_hash = checkpoint_fingerprint(checkpoint)
        args.output.mkdir(parents=True, exist_ok=True)
        config_fingerprint = generator_config_fingerprint(generator_config)
        rows = [
            {
                "partition": partition,
                "outcome": episode["terminal_reason"],
                "observation_mode": args.observation_mode,
                "generator_config": generator_config,
                "generator_config_fingerprint": config_fingerprint,
                "hazard_kinds": generated_hazard_kinds(episode.get("world_manifest")),
                "room_count": generated_room_count(episode.get("world_manifest")),
                "mechanics_signature": generated_mechanics_signature(episode.get("world_manifest")),
                "world_validation": generated_world_validation(episode.get("world_manifest")),
                **episode,
            }
            for partition, episodes in evaluated.items()
            for episode in episodes
        ]
        manifest = ExperimentManifest(
            scenario_id="procedural",
            seed=args.train_start,
            provider="tabular_q",
            observation_mode=args.observation_mode,
            memory_mode="none",
            memory_window=1,
            max_steps=args.max_steps,
            generator_version=1,
            generated_world={"config": generator_config} if generator_config is not None else {},
            world_distribution={name: tuple(seeds) for name, seeds in partitions.items()},
            agent_config={
                "algorithm": "tabular_q",
                "checkpoint": str(checkpoint),
                "checkpoint_fingerprint": checkpoint_hash,
                "learning_rate": args.learning_rate,
                "discount": args.discount,
                "epsilon": args.epsilon,
                "phase": "train_validate_test",
            },
        )
        manifest_path = manifest.persist(args.output)
        report = summarize_generalization(rows) | {
            "experiment_id": manifest.experiment_id,
            "experiment_manifest": manifest_path.name,
            "checkpoint": str(checkpoint),
            "checkpoint_fingerprint": checkpoint_hash,
            "engine_version": "rust-v1",
            "observation_mode": args.observation_mode,
            "world_distribution": partitions,
            "generator_config": generator_config,
            "generator_configs_by_partition": None,
            "generator_config_fingerprint": config_fingerprint,
            "generator_config_fingerprints_by_partition": None,
            "episode_results": rows,
        }
        (args.output / "tabular_generalization_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        export_jsonl(rows, args.output / "tabular_generalization_episodes.jsonl")
        print(json.dumps(report, indent=2))
    elif args.cmd == "train-mlp":
        if not args.server_url:
            p.error("MLP training requires --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            cfg = load_training_config(args.config, args.override)
            generator_config = (
                json.loads(Path(cfg.generator_config_path).read_text(encoding="utf-8")) if cfg.generator_config_path else None
            )
            encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=cfg.grid_radius))
            policy = MLPQPolicy(
                MLPQConfig(
                    obs_dim=encoder.feature_dim * cfg.num_frames,
                    hidden_dim=cfg.hidden_dim,
                    learning_rate=cfg.learning_rate,
                    discount=cfg.discount,
                    epsilon_start=cfg.epsilon_start,
                    epsilon_end=cfg.epsilon_end,
                    epsilon_decay_steps=cfg.epsilon_decay_steps,
                    target_update_tau=cfg.target_update_tau,
                    max_grad_norm=cfg.max_grad_norm,
                ),
                seed=cfg.policy_seed,
            )
            seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.episodes))
            episodes, train_stats = train_mlp_q(
                lambda: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=cfg.observation_mode)),
                policy,
                seeds,
                encoder=encoder,
                num_frames=cfg.num_frames,
                replay_capacity=cfg.replay_capacity,
                batch_size=cfg.batch_size,
                warmup_steps=cfg.warmup_steps,
                max_steps=cfg.max_steps,
                reward_scale=cfg.reward_scale,
                reward_clip=cfg.reward_clip,
                reset_options_for_seed=lambda seed: {
                    "generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}
                },
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        checkpoint = policy.save(args.checkpoint)
        checkpoint_hash = checkpoint_fingerprint(checkpoint)
        snapshot_path = snapshot_training_config(cfg, checkpoint.parent, f"{checkpoint.stem}.config.snapshot.json")
        manifest = ExperimentManifest(
            scenario_id="procedural",
            seed=cfg.seed_start,
            provider="mlp_q",
            observation_mode=cfg.observation_mode,
            memory_mode="none",
            memory_window=1,
            max_steps=cfg.max_steps,
            generator_version=1,
            generated_world={"config": generator_config} if generator_config is not None else {},
            agent_config={
                "algorithm": "mlp_q",
                "checkpoint": str(checkpoint),
                "checkpoint_fingerprint": checkpoint_hash,
                "config_snapshot": str(snapshot_path),
                "config_fingerprint": cfg.fingerprint(),
                "episodes": cfg.episodes,
                "phase": "train",
            },
        )
        manifest_path = manifest.persist(checkpoint.parent)
        print(
            json.dumps(
                {
                    "policy": "mlp_q",
                    "observation_mode": cfg.observation_mode,
                    "episodes": len(episodes),
                    "checkpoint": str(checkpoint),
                    "checkpoint_fingerprint": checkpoint_hash,
                    "config_snapshot": str(snapshot_path),
                    "experiment_manifest": str(manifest_path),
                    "mean_reward": sum(item["total_reward"] for item in episodes) / len(episodes),
                    "train_stats": train_stats,
                },
                indent=2,
            )
        )
    elif args.cmd == "train-dqn":
        if not args.server_url:
            p.error("DQN training requires --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            cfg = load_training_config(args.config, args.override)
            generator_config = (
                json.loads(Path(cfg.generator_config_path).read_text(encoding="utf-8")) if cfg.generator_config_path else None
            )
            encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=cfg.grid_radius))
            slam_dim = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=cfg.slam_radius)).feature_dim if cfg.use_slam_memory else 0
            obs_dim = (encoder.feature_dim + slam_dim) * cfg.num_frames
            dqn_policy = DuelingDQNPolicy(
                DuelingDQNConfig(
                    obs_dim=obs_dim,
                    hidden_dim=cfg.hidden_dim,
                    learning_rate=cfg.learning_rate,
                    discount=cfg.discount,
                    epsilon_start=cfg.epsilon_start,
                    epsilon_end=cfg.epsilon_end,
                    epsilon_decay_steps=cfg.epsilon_decay_steps,
                    target_update_tau=cfg.target_update_tau,
                    max_grad_norm=cfg.max_grad_norm,
                    double_dqn=cfg.double_dqn,
                    dueling=cfg.dueling,
                    noisy_net=cfg.noisy_net,
                ),
                seed=cfg.policy_seed,
            )
            seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.episodes))
            episodes, train_stats = train_dueling_dqn(
                lambda: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=cfg.observation_mode)),
                dqn_policy,
                seeds,
                encoder=encoder,
                num_frames=cfg.num_frames,
                use_slam_memory=cfg.use_slam_memory,
                slam_radius=cfg.slam_radius,
                replay_capacity=cfg.replay_capacity,
                batch_size=cfg.batch_size,
                warmup_steps=cfg.warmup_steps,
                max_steps=cfg.max_steps,
                reward_scale=cfg.reward_scale,
                reward_clip=cfg.reward_clip,
                intrinsic_reward_coef=cfg.intrinsic_reward_coef,
                n_step=cfg.n_step,
                per_alpha=cfg.per_alpha,
                per_beta_start=cfg.per_beta_start,
                per_beta_end=cfg.per_beta_end,
                reset_options_for_seed=lambda seed: {
                    "generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}
                },
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        checkpoint = dqn_policy.save(args.checkpoint)
        checkpoint_hash = checkpoint_fingerprint(checkpoint)
        snapshot_path = snapshot_training_config(cfg, checkpoint.parent, f"{checkpoint.stem}.config.snapshot.json")
        manifest = ExperimentManifest(
            scenario_id="procedural",
            seed=cfg.seed_start,
            provider="dueling_dqn",
            observation_mode=cfg.observation_mode,
            memory_mode="none",
            memory_window=1,
            max_steps=cfg.max_steps,
            generator_version=1,
            generated_world={"config": generator_config} if generator_config is not None else {},
            agent_config={
                "algorithm": "dueling_dqn",
                "use_slam_memory": cfg.use_slam_memory,
                "checkpoint": str(checkpoint),
                "checkpoint_fingerprint": checkpoint_hash,
                "config_snapshot": str(snapshot_path),
                "config_fingerprint": cfg.fingerprint(),
                "episodes": cfg.episodes,
                "phase": "train",
            },
        )
        manifest_path = manifest.persist(checkpoint.parent)
        print(
            json.dumps(
                {
                    "policy": "dueling_dqn",
                    "observation_mode": cfg.observation_mode,
                    "use_slam_memory": cfg.use_slam_memory,
                    "episodes": len(episodes),
                    "checkpoint": str(checkpoint),
                    "checkpoint_fingerprint": checkpoint_hash,
                    "config_snapshot": str(snapshot_path),
                    "experiment_manifest": str(manifest_path),
                    "mean_reward": sum(item["total_reward"] for item in episodes) / len(episodes),
                    "train_stats": train_stats,
                },
                indent=2,
            )
        )
    elif args.cmd == "train-ppo":
        if not args.server_url:
            p.error("PPO training requires --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            cfg = load_training_config(args.config, args.override)
            generator_config = (
                json.loads(Path(cfg.generator_config_path).read_text(encoding="utf-8")) if cfg.generator_config_path else None
            )
            encoder = ObservationEncoder(ObservationEncoderConfig(grid_radius=cfg.grid_radius))
            slam_dim = EgocentricSLAMMemory(EgocentricSLAMConfig(map_radius=cfg.slam_radius)).feature_dim if cfg.use_slam_memory else 0
            obs_dim = (encoder.feature_dim + slam_dim) * cfg.num_frames
            ppo_policy = MaskedPPOPolicy(
                MaskedPPOConfig(
                    obs_dim=obs_dim,
                    hidden_dim=cfg.hidden_dim,
                    learning_rate=cfg.learning_rate,
                    discount=cfg.discount,
                    gae_lambda=cfg.gae_lambda,
                    clip_eps=cfg.clip_eps,
                    value_coef=cfg.value_coef,
                    entropy_coef=cfg.entropy_coef,
                    max_grad_norm=cfg.max_grad_norm,
                    rollout_steps=cfg.rollout_steps,
                    update_epochs=cfg.update_epochs,
                    minibatch_size=cfg.minibatch_size,
                ),
                seed=cfg.policy_seed,
            )
            seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.episodes))
            episodes, train_stats = train_masked_ppo(
                lambda: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=cfg.observation_mode)),
                ppo_policy,
                seeds,
                encoder=encoder,
                num_frames=cfg.num_frames,
                use_slam_memory=cfg.use_slam_memory,
                slam_radius=cfg.slam_radius,
                max_steps=cfg.max_steps,
                reward_scale=cfg.reward_scale,
                reward_clip=cfg.reward_clip,
                intrinsic_reward_coef=cfg.intrinsic_reward_coef,
                reset_options_for_seed=lambda seed: {
                    "generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}
                },
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        checkpoint = ppo_policy.save(args.checkpoint)
        checkpoint_hash = checkpoint_fingerprint(checkpoint)
        snapshot_path = snapshot_training_config(cfg, checkpoint.parent, f"{checkpoint.stem}.config.snapshot.json")
        manifest = ExperimentManifest(
            scenario_id="procedural",
            seed=cfg.seed_start,
            provider="masked_ppo",
            observation_mode=cfg.observation_mode,
            memory_mode="none",
            memory_window=1,
            max_steps=cfg.max_steps,
            generator_version=1,
            generated_world={"config": generator_config} if generator_config is not None else {},
            agent_config={
                "algorithm": "masked_ppo",
                "use_slam_memory": cfg.use_slam_memory,
                "checkpoint": str(checkpoint),
                "checkpoint_fingerprint": checkpoint_hash,
                "config_snapshot": str(snapshot_path),
                "config_fingerprint": cfg.fingerprint(),
                "episodes": cfg.episodes,
                "phase": "train",
            },
        )
        manifest_path = manifest.persist(checkpoint.parent)
        print(
            json.dumps(
                {
                    "policy": "masked_ppo",
                    "observation_mode": cfg.observation_mode,
                    "use_slam_memory": cfg.use_slam_memory,
                    "episodes": len(episodes),
                    "checkpoint": str(checkpoint),
                    "checkpoint_fingerprint": checkpoint_hash,
                    "config_snapshot": str(snapshot_path),
                    "experiment_manifest": str(manifest_path),
                    "mean_reward": sum(item["total_reward"] for item in episodes) / len(episodes),
                    "train_stats": train_stats,
                },
                indent=2,
            )
        )
    elif args.cmd == "eval-policy":
        if not args.server_url:
            p.error("Policy evaluation requires --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            generator_config = json.loads(args.generator_config.read_text(encoding="utf-8")) if args.generator_config else None
            if generator_config is not None and not isinstance(generator_config, dict):
                raise ValueError("--generator-config must contain a JSON object")
            eval_policy, encoder_for_eval = _evaluation_policy(args)
            seeds = list(range(args.seed_start, args.seed_start + args.episodes))
            report = evaluate_policy(
                lambda: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=args.observation_mode)),
                eval_policy,
                seeds,
                max_steps=args.max_steps,
                encoder=encoder_for_eval,
                num_frames=args.num_frames,
                use_slam_memory=args.use_slam_memory,
                slam_radius=args.slam_radius,
                target_return=args.target_return,
                reset_options_for_seed=lambda seed: {
                    "generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}
                },
                export_trajectories_path=args.export_trajectories,
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "analyze":
        records = load_jsonl(args.trajectory)
        report = summarize_trajectory(records)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "compare":
        report = compare_benchmarks(json.loads(args.left.read_text(encoding="utf-8")), json.loads(args.right.read_text(encoding="utf-8")))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "compare-generalization":
        try:
            report = compare_generalization_reports(
                json.loads(args.left.read_text(encoding="utf-8")), json.loads(args.right.read_text(encoding="utf-8"))
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "audit-generalization":
        try:
            source_report = json.loads(args.report.read_text(encoding="utf-8"))
            report = audit_generalization_report(source_report)
            if args.manifest is not None:
                manifest = load_experiment_manifest(args.manifest)
                expected_distribution = {name: list(seeds) for name, seeds in (manifest.world_distribution or {}).items()}
                checks = {
                    "experiment_id": manifest.experiment_id,
                    "experiment_fingerprint": manifest.fingerprint(),
                    "engine_version": manifest.engine_version,
                    "provider": manifest.provider,
                    "model": manifest.model,
                    "observation_mode": manifest.observation_mode,
                    "world_distribution": expected_distribution,
                }
                if any(source_report.get(field) != expected for field, expected in checks.items()):
                    raise ValueError("generalization report does not match the supplied experiment manifest")
                report["experiment_manifest_checked"] = True
                report["experiment_manifest_fingerprint"] = manifest.fingerprint()
            else:
                report["experiment_manifest_checked"] = False
            if args.checkpoint is not None:
                expected = source_report.get("checkpoint_fingerprint")
                if not isinstance(expected, str) or not expected.startswith("sha256:"):
                    raise ValueError("generalization report does not declare a tabular checkpoint fingerprint")
                actual = checkpoint_fingerprint(args.checkpoint)
                if actual != expected:
                    raise ValueError("tabular checkpoint fingerprint does not match the generalization report")
                report["checkpoint_fingerprint_checked"] = True
                report["checkpoint_fingerprint"] = actual
            else:
                report["checkpoint_fingerprint_checked"] = False
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "filter":
        records = filter_trajectory(
            load_jsonl(args.trajectory), action_type=args.action_type, valid_only=args.valid_only, event_type=args.event_type
        )
        if args.csv:
            export_csv(
                [
                    {
                        **record,
                        "chosen_action": json.dumps(record.get("chosen_action")),
                        "events": json.dumps(record.get("events")),
                        "observation": json.dumps(record.get("observation")),
                        "metrics": json.dumps(record.get("metrics")),
                    }
                    for record in records
                ],
                args.output,
            )
        else:
            export_jsonl(records, args.output)
        print(json.dumps({"records": len(records), "output": str(args.output)}))
    elif args.cmd == "audit-dataset":
        try:
            report = summarize_world_model_dataset(load_jsonl(args.trajectory))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "audit-experiment":
        try:
            records = load_jsonl(args.trajectory) if args.trajectory else None
            report = audit_experiment_manifest(args.manifest, records)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.cmd == "verify-replay":
        print(json.dumps(verify_replay(json.loads(args.replay.read_text(encoding="utf-8"))), indent=2))
    elif args.cmd == "check-reproducibility":
        print(
            json.dumps(
                check_reproducibility(
                    json.loads(args.left.read_text(encoding="utf-8")), json.loads(args.right.read_text(encoding="utf-8"))
                ),
                indent=2,
            )
        )
    elif args.cmd == "study":
        if not args.server_url:
            p.error("Multi-seed studies require --server-url for the authoritative Rust simulation. Start .\\scripts\\dev.ps1 first.")
        try:
            cfg = load_training_config(args.config, args.override)
            policy_seeds = [int(s.strip()) for s in args.policy_seeds.split(",") if s.strip()]
            eval_seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes))
            generator_config = (
                json.loads(Path(cfg.generator_config_path).read_text(encoding="utf-8")) if cfg.generator_config_path else None
            )
            reward_cfg = (
                RewardConfig.model_validate(json.loads(args.reward_config.read_text(encoding="utf-8"))).model_dump(mode="json")
                if args.reward_config
                else None
            )
            report = run_multi_seed_study(
                lambda: EmbodiedEnv(
                    EmbodiedEnvConfig(server_url=args.server_url, observation_mode=cfg.observation_mode, reward_config=reward_cfg)
                ),
                cfg,
                train_policy_seeds=policy_seeds,
                eval_seeds=eval_seeds,
                output_dir=args.output,
                eval_checkpoints=args.eval_checkpoints,
                reset_options_for_seed=lambda seed: {
                    "generated_world": {"seed": seed, **({"config": generator_config} if generator_config is not None else {})}
                },
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        print(json.dumps(report, indent=2))
    elif args.cmd == "render-replay":
        try:
            replay_data = json.loads(args.replay.read_text(encoding="utf-8"))
            rendered = (
                render_replay_to_animated_svg(replay_data, args.output, cell_px=args.cell_px, fps=args.fps)
                if args.animated
                else render_replay_to_svg(replay_data, args.output, cell_px=args.cell_px)
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        print(json.dumps({"rendered": str(rendered), "animated": args.animated}, indent=2))
    elif args.cmd == "train-iql":
        try:
            iql_policy, iql_stats = train_iql(
                load_jsonl(args.trajectory),
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                expectile_tau=args.expectile_tau,
                seed=args.seed,
            )
            saved_iql = iql_policy.save(args.checkpoint)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        print(
            json.dumps(
                {
                    "policy": "iql",
                    "checkpoint": str(saved_iql),
                    "checkpoint_fingerprint": checkpoint_fingerprint(saved_iql),
                    "train_stats": iql_stats,
                },
                indent=2,
            )
        )
    elif args.cmd == "train-dt":
        try:
            dt_policy, dt_stats = train_decision_transformer(
                load_jsonl(args.trajectory),
                context_len=args.context_len,
                embed_dim=args.embed_dim,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                seed=args.seed,
            )
            saved_dt = dt_policy.save(args.checkpoint)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        print(
            json.dumps(
                {
                    "policy": "decision_transformer",
                    "checkpoint": str(saved_dt),
                    "checkpoint_fingerprint": checkpoint_fingerprint(saved_dt),
                    "train_stats": dt_stats,
                },
                indent=2,
            )
        )
    elif args.cmd == "list-experiments":
        print(json.dumps({"root": str(args.root), "experiments": list_experiments(args.root)}, indent=2))
    elif args.cmd == "index-experiments":
        db = ExperimentIndexDB(args.db)
        indexed = db.index_directory(args.root)
        print(
            json.dumps(
                {
                    "db": str(args.db),
                    "indexed": indexed,
                    "experiments": db.query_experiments(provider=args.provider, observation_mode=args.observation_mode),
                    "studies": db.query_studies(algorithm=args.algorithm),
                },
                indent=2,
            )
        )
    elif args.cmd == "prune-runs":
        try:
            print(json.dumps(prune_old_runs(args.runs_dir, keep_latest=args.keep_latest, dry_run=not args.apply), indent=2))
        except ValueError as error:
            p.error(str(error))
    elif args.cmd == "ood-matrix":
        if not args.server_url:
            p.error("OOD matrix evaluation requires --server-url for the authoritative Rust simulation.")
        try:
            ood_policy, ood_encoder = _evaluation_policy(args)
            seeds = list(range(args.seed_start, args.seed_start + args.episodes))
            report = run_ood_matrix(
                lambda mode: EmbodiedEnv(EmbodiedEnvConfig(server_url=args.server_url, observation_mode=mode)),
                ood_policy,
                seeds,
                max_steps=args.max_steps,
                encoder=ood_encoder,
                num_frames=args.num_frames,
                use_slam_memory=args.use_slam_memory,
                slam_radius=args.slam_radius,
                output_dir=args.output,
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            p.error(str(error))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
