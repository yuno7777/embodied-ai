# Embodied Worlds

Embodied Worlds is a local research platform for evaluating an AI policy inside a deterministic, partially observed simulated body. A provider proposes a single structured action. The authoritative engine validates it, changes the world, emits events, and returns only the observation the body may perceive.

See [the research architecture and capability status](docs/research-architecture.md) for the authoritative system boundary, implemented capabilities, and explicit current limitations.
The current conservative capability assessment is in [research readiness](docs/research-readiness.md).

```mermaid
flowchart LR
  subgraph Policy & RL Layer [Python Policy & RL Pipeline]
    ENC[ObservationEncoder + FrameStack]
    RB[ReplayBuffer ring]
    POL[MLPQPolicy / TabularQPolicy / Gemini / Scripted]
    CFG[Experiment Config + Snapshot]
    EVAL[Deterministic Evaluator + Latency/Hz]
    ENC --> POL
    RB --> POL
    CFG --> POL
    POL --> EVAL
  end
  subgraph Sim [Authoritative Rust Simulation]
    SRV[sim-server Axum HTTP/WS]
    CORE[sim-core deterministic engine + generator]
    SRV <--> CORE
  end
  POL -->|validated ActionRequest| SRV
  SRV -->|filtered public Observation + events| ENC
  SRV --> OBS[Next.js observer]
  EVAL --> DATA[JSONL / Parquet / Experiment Manifest]
```

## Project structure

```text
embodied-ai/
├── configs/
│   ├── experiments/          # Versioned RL configs (tabular-baseline-v1, mlp-q-v1, dueling-dqn-v1, masked-ppo-v1)
│   ├── generator/            # Procedural 2–5 room, hazard & multi-key lock-chain configs (`multi-key-chain-v1.json`)
│   └── rewards/              # Authoritative reward profiles (`exploration-v1.json`, `dense-shaping-v1.json`)
├── embodied_ai/
│   ├── environment.py        # Gymnasium-style EmbodiedEnv over Rust HTTP API
│   ├── vec_env.py            # Parallel VecEmbodiedEnv with auto-reset & optional PyTorch hook
│   ├── gym_adapter.py        # Gymnasium-compatible adapter (SB3 / CleanRL / MaskablePPO ready)
│   ├── maze_bridge.py        # enlite-ai/maze architecture bridge (CoreEnv, SpaceInterfaces, EventService, KPIRecorder)
│   ├── observation_encoder.py# Normalized float32 tensor encoder, egocentric grid, action mask, FrameStack
│   ├── slam_memory.py        # Non-privileged Egocentric Cognitive Map / SLAM belief memory
│   ├── replay_buffer.py      # Fixed-memory NumPy ReplayBuffer & PrioritizedReplayBuffer (PER)
│   ├── learning.py           # TabularQPolicy + MLPQPolicy (Adam, grad clip, full checkpoint resume)
│   ├── dqn.py                # Double/Dueling DQN with PER & full checkpoint resume
│   ├── ppo.py                # Masked-Action PPO with GAE-lambda & RolloutBuffer
│   ├── curriculum.py         # Procedural difficulty CurriculumScheduler & L* path efficiency
│   ├── evaluator.py          # Fixed-seed deterministic eval harness (return, success, latency/Hz, JSONL)
│   ├── study.py              # Multi-seed study runner (IQM, IQR, 95% bootstrap CIs, Markdown tables)
│   ├── rollout_renderer.py   # Headless zero-dependency SVG trajectory renderer
│   ├── logging_utils.py      # Pluggable JsonlMetricLogger + optional TensorBoard / W&B adapters
│   ├── experiment_config.py  # Pydantic config loader, CLI key=value overrides & SHA-256 snapshotting
│   ├── datasets.py           # JSONL/Parquet export, world-model transitions & StreamingTrajectoryWriter
│   ├── benchmark.py          # Multi-run benchmarks, Wilson 95% CIs, exact paired tests, generalization
│   ├── experiments.py        # Immutable ExperimentManifest & provenance auditing
│   ├── providers.py          # Scripted, Cautious, Explorer, RandomValid & opt-in Gemini adapters
│   ├── runner.py             # Remote rollout orchestration & RustRunClient
│   ├── schemas.py            # Canonical Pydantic v2 wire & trajectory schemas
│   └── cli.py                # Unified CLI entrypoint (`embodied-ai`)
├── rust/crates/
│   ├── sim-core/             # Authoritative world model, procedural generator, solvability checks
│   └── sim-server/           # Axum HTTP/WebSocket API & replay persistence
├── frontend/observer/        # Next.js 2D live observer & replay console
├── tests/                    # Fast CPU unit & 2-step train/eval smoke tests (pytest)
└── .github/workflows/ci.yml  # CI: ruff, mypy, pytest, cargo fmt/clippy/test
```

## Current V1

The Survival Room has two connected rooms, a locked exit, key locker, food, water, an electrical hazard, an NPC, seeded deterministic ambient events, a seed-dependent service-door perturbation, and resource constraints. Procedural worlds independently vary between validated two- and three-room corridor graphs. The Rust workspace contains the authoritative engine and Axum server source. The Python package provides mock providers, a Gemini adapter, compact episodic context, run orchestration, JSONL/Parquet output, and a repeatable benchmark CLI. The Next.js observer is a separate local process with a manual-control baseline.

## Prerequisites

- Python 3.12+
- Node 24.15 or newer in the 24.x series for the observer and its test dependencies
- Rust stable plus Microsoft C++ Build Tools on Windows for the Rust server

Docker is intentionally not required for the current local setup.

## Setup

From the checkout, use Python 3.12 and a Rust toolchain with Cargo for native rollouts.

```sh
python bootstrap.py --native
```

Activate with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell.
The installer reuses the environment. Omit `--native` for Python-only tools, add `--dev` for tests,
or add `--ml` to install PyTorch for neural training. For a specific CUDA build, install the
appropriate PyTorch wheel in the environment and verify with `embodied doctor --require cuda`.

```sh
embodied doctor --json --require native
embodied throughput --envs 1 32 128 --ticks 128 --repeats 5
embodied arena --help
embodied arena --physics --seed 43 --output data/exports/terrain.html
embodied train --help
embodied tune --help
embodied train-navigation --help
embodied evaluate --help
embodied evaluate-native --help
embodied finetune --help
```

The throughput benchmark measures wait actions after five warmup ticks, including observation
encoding and action masks. Use `--native-only` to skip the JSON comparison. Compare the same
environment counts, CPU thread settings and release builds. The speedup column compares transports
within the current build. Training and rendering require separate measurements.

### Manual development setup and optional observer

```powershell
python -m pip install -e ".[dev]"
npm install --prefix frontend/observer
```

Copy `.env.example` to `.env`, then set `GEMINI_API_KEY` only when using Gemini. Never commit that file.

## Fast local runs

[Train an action-conditioned world model](docs/latent-dynamics.md) and compare the frozen GRU with optional lookahead using `embodied dynamics --help`.

[Train one recurrent physics policy across four layouts](docs/recurrent-physics.md) with `embodied recurrent train gru.pt`. Compare against `embodied recurrent evaluate gru.pt --reset-memory`.

[Compare spatial memory and visit counts](docs/spatial-evaluation.md) on fresh layouts with `embodied spatial gru.pt --holdout`.

[Profile survival and confirmed door progress](docs/survival.md) with `embodied survival actor.pt --holdout`.

[Audit demonstrated routes and compare the planner with a frozen policy](docs/recurrent-curriculum.md#public-planner-audit) using `embodied planner-audit --holdout --actor gru.pt`.

[Train a navigation policy from planner demonstrations](docs/physics-imitation.md) with `embodied imitate train trail.pt` and evaluate it with `embodied imitate evaluate trail.pt`.

[Train DQN or PPO with arena physics and evaluate held-out worlds](docs/native-training.md#physics-training-and-held-out-evaluation) using `embodied train dqn --physics` and `embodied evaluate-native` with a saved checkpoint.

[Run a two-agent match and open a 3D replay](docs/arena.md), or enable automatic curriculum progression and loop recovery.

For generated single-key worlds, see [recurrent navigation and planner benchmarks](docs/navigation.md) for training, checkpoint recovery and evaluation against six other policies.

After installing the Python package, start an optimized server from the repository root in Bash or PowerShell. The first build compiles the Rust dependencies.

```sh
cd rust
cargo run --locked --release -p sim-server
```

In another terminal at the repository root, run a repeatable benchmark without an API key.

```sh
python -m scripts.benchmark_runtime --server-url http://127.0.0.1:8080
```

The default saves a resumable replay after every step. For training, set `SIM_PERSIST_MODE=terminal` before starting the server to save only completed episodes, or `none` to skip replay files entirely. Neither option saves mid-episode checkpoints. See [runtime measurements and native setup](docs/benchmarking.md#runtime-comparison) for reproducible settings and limitations.

For batched training without a server or API key, see [native Double DQN and PPO](docs/native-training.md). The guide covers CPU and CUDA setup, checkpoint recovery, distributed workers, throughput measurements and the optional server replay journal.

## Run individual processes

Start all three as independent background processes, with health checks and logs under `data/local-processes/`:

```powershell
.\scripts\start-local.ps1
```

The Windows launcher builds the optimized Rust server by default. Pass `-DebugBuild` for a faster development build or `-NoBrowser` to skip opening a browser. The commands below remain available when you want each process in its own terminal.

Terminal 1 (authoritative Rust API):

```powershell
.\scripts\dev.ps1
```

The Rust process uses `SIM_SERVER_PORT` when it is set; otherwise it uses `8080`. Keep the observer's `NEXT_PUBLIC_SIM_SERVER_URL` and `NEXT_PUBLIC_SIM_WS_URL` aligned if you choose a different port.

Terminal 2 (Next.js observer):

```powershell
npm run dev --prefix frontend/observer
```

Terminal 3 (optional browser-to-provider control service):

```powershell
python -m embodied_ai.agent_service --server-url http://127.0.0.1:8080
```

Open `http://localhost:3000`.

The helper configures the local Windows Rust toolchain. It is the only simulation server; Python only orchestrates model decisions through the Rust HTTP API. With Terminal 3 running, choose a provider and observation mode in the observer and select **Start agent**. It returns the authoritative run ID immediately, while the provider continues independently and the Rust WebSocket streams the live simulation. Use **Start manual** for the human-control baseline.

Every browser-launched provider run writes an immutable experiment manifest before rollout. After Rust creates the run, the agent service reconciles its scenario/version, seed, observation mode, generated-world manifest, generator version, and reward profile from authoritative metadata before it exposes the completed export. Its trajectory records carry the same experiment ID, and the completed local-run status retains the manifest path even when a provider fails before emitting trajectory steps. The observer exposes that manifest as a download beside JSONL and Parquet exports.

## Run policies and benchmarks

Generate a deterministic symbolic world without starting an episode:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8080/api/worlds/generate -ContentType application/json -Body '{"seed":42}'
```

For a built-in split experiment, assert the partition at generation time. Rust rejects a seed that does not belong to the requested partition:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8080/api/worlds/generate -ContentType application/json -Body '{"seed":9000,"partition":"test"}'
```

Start an authoritative episode directly from that generator family:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8080/api/runs -ContentType application/json -Body '{"generated_world":{"seed":42}}'
```

The response contains an immutable `world_manifest` with generator version, seed, hash, generation attempt, dimensions, scenario definition, and solvability validation. Default train, validation, and test seed partitions are disjoint. A procedural request may assert one of those partitions (`train`, `validation`, or `test`); custom experimental seed lists remain manifest-defined.

To ask Rust which default partition owns a seed, use `GET /api/worlds/partition/{seed}`. Seeds outside the configured distribution return `404` instead of being guessed.

```powershell
python -m embodied_ai.cli run --scenario survival_room --provider scripted --seed 42 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --generated-world-seed 42 --provider random_valid --seed 42 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --generated-world-seed 42 --generator-config configs/generator/compact-v1.json --provider random_valid --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --generated-world-seed 42 --generator-config configs/generator/three-room-v1.json --provider random_valid --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --generated-world-seed 42 --generator-config configs/generator/multi-key-chain-v1.json --provider explorer --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --scenario survival_room --reward-config configs/rewards/exploration-v1.json --provider scripted --seed 42 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli benchmark --scenario survival_room --provider scripted --runs 20 --seed-start 1000 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli benchmark-scale --provider random_valid --runs 64 --workers 1,8,32,64 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli generalize --provider scripted --train-start 0 --train-count 20 --validation-start 8000 --validation-count 10 --test-start 9000 --test-count 10 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli generalize --provider cautious --train-generator-config configs/generator/two-room-v1.json --validation-generator-config configs/generator/three-room-v1.json --test-generator-config configs/generator/three-room-v1.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli generalize --provider cautious --observation-mode noisy --server-url http://127.0.0.1:8080
python -m embodied_ai.cli generalize --provider gemini --model YOUR_GEMINI_MODEL --server-url http://127.0.0.1:8080
python -m embodied_ai.cli audit-generalization --report data/exports/generalization/generalization_report.json
python -m embodied_ai.cli audit-generalization --report data/exports/generalization/generalization_report.json --manifest data/exports/generalization/YOUR_EXPERIMENT.experiment.json
python -m embodied_ai.cli audit-generalization --report data/exports/tabular-generalization/tabular_generalization_report.json --checkpoint data/checkpoints/tabular_q_generalization.json
python -m embodied_ai.cli audit-dataset --trajectory data/runs/YOUR_RUN.trajectory.jsonl
python -m embodied_ai.cli audit-experiment --manifest data/runs/YOUR_EXPERIMENT.experiment.json --trajectory data/runs/YOUR_RUN.trajectory.jsonl
python -m embodied_ai.cli compare-generalization --left data/exports/experiment-a/generalization_report.json --right data/exports/experiment-b/generalization_report.json
python -m embodied_ai.cli train-tabular --episodes 100 --checkpoint data/checkpoints/tabular_q.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli evaluate-tabular --checkpoint data/checkpoints/tabular_q.json --seed-start 9000 --episodes 20 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli train-mlp --config configs/experiments/mlp-q-v1.json --override episodes=20 --override learning_rate=0.001 --checkpoint data/checkpoints/mlp_q.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli train-dqn --config configs/experiments/dueling-dqn-v1.json --override episodes=20 --checkpoint data/checkpoints/dueling_dqn.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli train-ppo --config configs/experiments/masked-ppo-v1.json --override episodes=20 --checkpoint data/checkpoints/masked_ppo.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli eval-policy --checkpoint data/checkpoints/dueling_dqn.json --use-slam-memory --seed-start 9000 --episodes 20 --export-trajectories data/exports/dqn_eval.jsonl --output data/exports/dqn_eval_report.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli eval-policy --checkpoint data/checkpoints/masked_ppo.json --use-slam-memory --seed-start 9000 --episodes 20 --export-trajectories data/exports/ppo_eval.jsonl --output data/exports/ppo_eval_report.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli study --config configs/experiments/dueling-dqn-v1.json --policy-seeds 0,1,2 --eval-seed-start 9000 --eval-episodes 10 --eval-checkpoints 4 --reward-config configs/rewards/dense-shaping-v1.json --output data/exports/dqn-study --server-url http://127.0.0.1:8080
python -m embodied_ai.cli ood-matrix --checkpoint data/checkpoints/dueling_dqn.json --use-slam-memory --seed-start 9000 --episodes 5 --output data/exports/ood-matrix --server-url http://127.0.0.1:8080
python -m embodied_ai.cli train-iql --trajectory data/runs/YOUR_RUN.trajectory.jsonl --checkpoint data/checkpoints/iql.json
python -m embodied_ai.cli train-dt --trajectory data/runs/YOUR_RUN.trajectory.jsonl --checkpoint data/checkpoints/decision_transformer.json
python -m embodied_ai.cli eval-policy --checkpoint data/checkpoints/decision_transformer.json --target-return 50 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli eval-policy --provider hierarchical --server-url http://127.0.0.1:8080
python -m embodied_ai.cli render-replay --replay data/runs/YOUR_RUN.replay.json --output data/exports/rollout.svg --animated --fps 4
python -m embodied_ai.cli list-experiments --root data
python -m embodied_ai.cli index-experiments --root data --db data/experiment_index.sqlite
python -m embodied_ai.cli prune-runs --runs-dir data/runs --keep-latest 20
python scripts/bench_throughput.py --server-url http://127.0.0.1:8080 --steps 256 --num-envs 4
python -m embodied_ai.cli eval-policy --provider cautious --seed-start 9000 --episodes 20 --output data/exports/cautious_eval.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli train-tabular --observation-mode noisy --episodes 100 --checkpoint data/checkpoints/tabular_q_noisy.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli evaluate-tabular --observation-mode noisy --checkpoint data/checkpoints/tabular_q_noisy.json --seed-start 9000 --episodes 20 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli train-tabular --generator-config configs/generator/two-room-v1.json --checkpoint data/checkpoints/tabular_q_two_room.json --server-url http://127.0.0.1:8080
python -m embodied_ai.cli evaluate-tabular --generator-config configs/generator/three-room-v1.json --checkpoint data/checkpoints/tabular_q_two_room.json --seed-start 9000 --episodes 20 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli generalize-tabular --train-count 100 --validation-count 20 --test-count 20 --checkpoint data/checkpoints/tabular_q_generalization.json --output data/exports/tabular-generalization --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --provider gemini --max-wall-seconds 300 --max-total-tokens 20000 --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --provider cautious --observation-mode noisy --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --provider cautious --policy-state-mode preserve --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --provider cautious --resume-run-id YOUR_LIVE_RUN_ID --server-url http://127.0.0.1:8080
python -m embodied_ai.cli run --provider cautious --restore-replay-id YOUR_PERSISTED_REPLAY_ID --server-url http://127.0.0.1:8080
```

For `--resume-run-id` and `--restore-replay-id`, the resulting experiment
manifest is reconciled from the Rust replay metadata rather than the CLI's
defaults. It therefore records the original scenario and version, seed,
observation mode, generated-world manifest, generator version, and reward
profile even when the continued run is already terminal and produces no new
trajectory rows.

Start the Rust server before either command. Rust events are persisted as replayable JSONL plus a structured replay record (including initial and per-step researcher snapshots and the exact filtered observations supplied to the agent) under `data/runs/`; the observer library loads those saved replays after a server restart and supports step/playback controls. Its decision panel shows bounded policy telemetry when supplied, never private reasoning or hidden world state. The Python run and benchmark commands also export step-level Rust observations, decisions, events and metrics as JSONL/Parquet.

`generalize` creates only procedural worlds, keeps its three seed sets disjoint, and writes `generalization_report.json` plus per-episode JSONL. Its defaults match Rust's declared train (`0..7999`), validation (`8000..8999`), and test (`9000..9999`) partitions; explicit ranges remain available for a separately documented experimental split. `--generator-config` applies one config to every split. Alternatively, the three per-partition config flags record a distinct train/validation/test layout or hazard-rule distribution, for example a two-room/electrical training family versus three-room/fire held-out worlds. Each episode records the actual generated hazard kinds, room count, joint mechanics signature, and Rust constraint-validation result from the world manifest; each split summary stratifies outcomes by hazard family, room topology, and their joint composition, and records manifested/solvable-world counts, with a Wilson 95% interval for every binary-success slice. `--observation-mode` is persisted in the report, every episode row, and the experiment manifest; compare policies only within a matching sensor mode. Its report includes each split's config, success rate with a Wilson 95% interval, reward, episode length, invalid-action rate, exploration/resource metrics, failure reasons, steps/sec, and train-to-held-out gaps. It evaluates policies; it does not train them.

`compare-generalization` compares split metrics, held-out gaps, hazard-kind success rates, room-topology success rates, and joint mechanics success rates only after verifying complete provenance: report and engine versions, sensor mode, seed distribution, generator configuration, and (when present) every episode row against its declared split and summary. Its output identifies the left/right provider and model labels. When both reports retain episode rows, it also reports paired per-seed outcome counts (both success, left-only success, right-only success, neither), discordant-pair counts, and an exact two-sided paired-success p-value for every split, and rejects paired Rust world-manifest mismatches. It rejects missing or incompatible metadata instead of producing misleading deltas.

`audit-generalization` performs that provenance check on one report and emits a compact receipt containing its experimental conditions, canonical generator-config fingerprints, split counts, and whether episode-level evidence was checked. It is local and read-only; use it before comparing, archiving, or sharing a report.

`audit-experiment` is the corresponding local, read-only check for one immutable experiment manifest. It first verifies the persisted fingerprint, then, when given a JSONL trajectory, requires every row to carry the same experiment ID, observation mode, generated-world manifest, and configured policy-state mode. Versioned runner rows must additionally match the manifest's scenario ID/version, seed, provider, and model. New runner exports identify themselves as `trajectory_schema_version: 1` and are structurally validated before JSONL output. It rejects mixed run IDs or altered provenance instead of treating nearby-looking artifacts as one experiment.

`run --reward-config <path>` accepts one complete JSON reward profile and submits it to the Rust authority. The exact profile is pinned into the experiment manifest and copied to each trajectory row; `audit-experiment` verifies it when the manifest declares one. Use this for evaluator ablations, not as a substitute for changing world-transition rules.

Benchmark summaries report control wall-clock measurements and mean episode-initialization latency separately from `simulation_steps_per_second`, which is derived from the Rust server's authoritative per-step simulation timings. Initialization latency is local Rust HTTP/create overhead, not a simulator-throughput claim; provider/model latency is likewise not presented as simulator throughput.

`scripted`, `mock_reasoning`, and `random_valid` require no API key. The Gemini adapter uses the official `google-genai` SDK, structured JSON output, timeouts and post-response Pydantic validation; it is intentionally opt-in.

`train-tabular` is a small infrastructure-validation RL baseline. It learns a tabular Q-function from the selected public observation mode, submits every action to Rust, and saves a reloadable JSON checkpoint. It proposes open/pickup actions only for locally reachable public entities and `use_item` only for public carried-item IDs. Train and evaluation each persist an immutable experiment manifest beside that checkpoint, recording its SHA-256 content fingerprint, observation mode, procedural generator config, seed start, episode count, and tabular hyperparameters where applicable. Use matching `--observation-mode` and `--generator-config` values for straightforward train/test comparisons; intentionally different values are perception/layout-shift experiments and should be labeled as such. It is intentionally not a claim of competitive agent performance.

Custom policies can use the headless adapter directly. `distribution` is a named Rust-generated-world partition; it is not a Python-side scenario selector. `world_partition` remains a compatible alias for existing callers.

```python
from embodied_ai.environment import EmbodiedEnv, EmbodiedEnvConfig

with EmbodiedEnv(distribution="train", observation_mode="normal") as env:
    observation, info = env.reset(seed=123)
    while True:
        observation, reward, terminated, truncated, info = env.step(policy.act(observation))
        if terminated or truncated:
            break
```

`generalize-tabular` trains once on an explicit procedural train split, freezes the checkpoint, then evaluates that same policy over train, validation, and test splits. It writes an immutable manifest, per-episode JSONL, and a held-out-gap report with authoritative invalid-action, exploration, resource-efficiency, local rollout-throughput, generated hazard/topology, and Rust world-validation metrics. It is a lifecycle and generalization measurement tool, not a performance claim.

If an in-run provider call exhausts its retries, the runner marks the authoritative run as `provider_error`, persists the partial replay, and returns a clean terminal result instead of leaving an active run behind.

With `GEMINI_API_KEY` set in `.env`, run Gemini against the Rust authority with:

```powershell
python -m embodied_ai.cli run --provider gemini --server-url http://127.0.0.1:8080
```

Pass `--model <Gemini model name>` to override `GEMINI_MODEL`, `--max-steps <positive integer>` to create an authoritative run with a shorter timeout, or `--observation-mode minimal|normal|rich|noisy|oracle` for a reproducible perception ablation. `normal` is local symbolic perception, `noisy` applies deterministic 20% local-cell dropout, and `oracle` exposes the full symbolic map only as an explicitly labeled research baseline. Oracle results must not be compared as restricted-perception agent performance.

## Expected metrics & baselines

All entries clearly distinguish **Verified** local checks from **TBD** full-scale studies (no synthetic or estimated metrics are reported):

| Policy / Suite | Scope | Status | Verified Output / Notes |
| --- | --- | --- | --- |
| `scripted` (catalog `survival_room`) | Live Rust server smoke (`scripts/smoke_test.ps1`, seed 42) | **Verified** | Escapes deterministically (`terminal_reason: escaped`), replay & reward-profile provenance validated |
| `MaskedPPOPolicy` + `intrinsic=0.1` + `EgocentricSLAMMemory` + `dense-shaping-v1.json` | Live Rust `sim-server` (`--release`, `SIM_PERSIST_MODE=none`) 3-seed study (16 eps × 48 steps, eval `9000..9004`) | **Verified** | Return IQM **`-49.47`** (95% CI `[-54.40, -45.20]`), `invalid_action_rate=0.0`, `1,944 Hz` |
| `DuelingDQNPolicy` (NoisyNet + `n_step=3` + `intrinsic=0.1`) + SLAM + `dense-shaping-v1.json` | Live Rust `sim-server` (`--release`, `SIM_PERSIST_MODE=none`) 3-seed study (16 eps × 48 steps, eval `9000..9004`) | **Verified** | Return IQM **`-51.93`** (95% CI `[-59.40, -48.00]`), `invalid_action_rate=0.0`, `2,479 Hz` |
| `DuelingDQNPolicy` + PER + `EgocentricSLAMMemory` + `dense-shaping-v1.json` | Live Rust `sim-server` 2-seed study (8 train eps × 64 steps, 2 checkpoints, eval `9000..9003`) | **Verified** | Learning curve `-62.75` (ep 4) → `-61.0` (ep 8, 95% CI `[-62.0, -60.0]`), `invalid_action_rate=0.0`, `5,588 Hz`, `learning_curve.svg` generated |
| `DuelingDQNPolicy` + PER + `EgocentricSLAMMemory` | Live Rust `sim-server` smoke (10 train eps × 64 steps, eval seeds `9000..9004`) | **Verified** | 640 env steps / 609 optim steps (`mean_loss=0.00083`, `mean_td_error=0.0425`); eval return `-83.6 ± 39.2`, invalid-action rate `0.153`, inference `0.2085 ms` (`4,796 Hz`) |
| `MaskedPPOPolicy` + GAE + `EgocentricSLAMMemory` | Live Rust `sim-server` smoke (10 train eps × 64 steps, eval seeds `9000..9004`) | **Verified** | 640 env steps / 5 updates (`mean_policy_loss=-0.00386`, `mean_value_loss=0.00240`, `approx_kl=0.00019`); eval return `-186.0 ± 5.06`, inference `0.5347 ms` (`1,870 Hz`) |
| `MLPQPolicy` + `ReplayBuffer` + `FrameStack` | CPU 2-step train + deterministic eval smoke (`tests/test_rl_pipeline.py`) | **Verified** | Finite forward/backward passes, L2 grad clipping enforced, exact checkpoint resume (weights + Adam + RNG), structured latency/Hz & JSONL export |
| `TabularQPolicy` | CPU 2-step train + deterministic eval smoke (`tests/test_rl_pipeline.py`, `tests/test_learning.py`) | **Verified** | Truncation bootstrapping preserved, read-only greedy eval, exact RNG state checkpoint resume |
| Full multi-seed RL study (500+ episodes) | Procedural train/val/test generalization curves | **TBD** | Run `train-dqn` / `train-ppo` at larger step budgets against `sim-server` and archive the generated manifests |
| `GeminiProvider` | Held-out procedural benchmark (`generalize --provider gemini`) | **TBD** | Requires opt-in `GEMINI_API_KEY`; compare only within identical `observation_mode` |

## Verify

```powershell
ruff check embodied_ai tests
mypy embodied_ai
python -m pytest -q
.\scripts\test_all.ps1
.\scripts\validate-scenario.ps1
```

Run the complete no-Docker smoke test (it starts and stops a temporary Rust process, executes the scripted Python policy with the checked-in reward profile, then validates replay versioning plus reward-profile provenance across the manifest, trajectory, and replay):

```powershell
.\scripts\smoke_test.ps1
```

Benchmark the Rust core directly (no browser, server, or model call):

```powershell
.\scripts\use-rust-env.ps1
Push-Location rust
cargo bench -p sim-core
Pop-Location
```

## Known limitations

For a real-browser smoke test, start the three local processes, then run:

```powershell
.\scripts\browser-smoke.ps1
```

This uses pinned `agent-browser` tooling through npm and your installed Chrome (override `-BrowserPath` if needed). It creates a two-step manual run, checks live state, filters, read-only replay navigation, light theme, mobile overflow, and page errors. Screenshots are saved under `data/browser-smoke/`. No browser binary is downloaded and existing browser profiles are not used.

PostgreSQL metadata and full Rust/Python schema parity are not complete yet. The current local workflow deliberately uses individual Rust, Python, and Next.js processes; replay and JSONL persistence remain available without a database service. The Rust server discovers canonical `scenario.rust.json` files beneath `scenarios/` (or `SIM_SCENARIO_DIR`) and accepts `scenario_id` at run creation. These limitations are documented rather than masked with fake success claims.

See [ARCHITECTURE.md](ARCHITECTURE.md), [RESEARCH.md](RESEARCH.md), [scenario authoring](docs/scenario-authoring.md), and [benchmarking](docs/benchmarking.md).
