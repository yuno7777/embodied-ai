# Benchmarking

Run a repeatable local benchmark without a model key:

```powershell
python -m embodied_ai.cli benchmark --scenario survival_room --provider scripted --runs 20 --seed-start 1000 --concurrency 4 --server-url http://127.0.0.1:8080
```

The command writes `benchmark_summary.json`, Parquet datasets, and CSV mirrors to `data/exports/`. `--concurrency` is bounded to 1–32 and results remain ordered by seed. Authoritative remote benchmarks also write step trajectories, events, and decisions. A live Gemini benchmark records provider attempts, input/output/cached/total token counts, cumulative token use, and latency when available; unavailable values remain null rather than guessed.

Compare two summaries and export the directional deltas:

```powershell
python -m embodied_ai.cli compare --left data/baseline/benchmark_summary.json --right data/candidate/benchmark_summary.json --output data/comparison.json
```

Run the Rust API as a separate process for every provider and target it explicitly:

```powershell
.\scripts\dev.ps1
python -m embodied_ai.cli benchmark --provider mock_reasoning --runs 20 --server-url http://127.0.0.1:8080
```

The benchmark report records the selected provider. Python providers only propose actions; the Rust engine remains the authority for every benchmark.

Inspect a single exported JSONL trajectory locally without a server or model key:

```powershell
python -m embodied_ai.cli analyze --trajectory data/runs/<run-id>.trajectory.jsonl
python -m embodied_ai.cli filter --trajectory data/runs/<run-id>.trajectory.jsonl --valid-only --action-type move --output data/moves.csv --csv
python -m embodied_ai.cli verify-replay --replay data/runs/<run-id>.replay.json
python -m embodied_ai.cli check-reproducibility --left data/run-a.replay.json --right data/run-b.replay.json
```

The report validates contiguous decisions and reports action/event distributions, valid-action rate, available provider latency, and the final authoritative metric and score breakdown. The normalized score is transparent: task success contributes 100, health contributes up to 10, invalid actions cost 2 each, and every step costs 0.1; the final value is clamped to 0–100.

## Rust core performance

Replay `control` statistics measure non-overlapping wall-clock intervals. New runs default to provider control; the observer creates manual runs with `controller: "manual"`. Pausing starts paused time; the first paused manual step starts manual-control time until resume returns to the run's original controller. Terminal runs freeze all counters, and restoring a replay excludes offline downtime. These values include waiting/thinking time, unlike the earlier execution-only counters, so old exports are not directly comparable. `simulation_latency_us` stores engine execution latency for each submitted step, separately from the Python HTTP round-trip latency.

Agent context defaults to the five most recent actions. Set `--memory-window 1..100` on the run command, or use the observer's Memory window field, to change this bound. Observations retained by Python use the same bound; `memory_mode=none` still supplies no memory. Known facts remain independently capped at 12 in the provider payload. Policy-local state has a separate lifecycle: `--policy-state-mode reset` is the reproducible default, while `preserve` is an explicitly persisted option for a reused policy instance in a continual-memory experiment.

Benchmark exports separately record episode initialization latency: the local Python-to-Rust `create` or replay-restore request, including local HTTP/serialization overhead. It is not engine execution time and is never folded into `simulation_steps_per_second`. The simulation core is benchmarked separately from HTTP, rendering and provider latency:

```powershell
.\scripts\use-rust-env.ps1
Push-Location rust
cargo bench -p sim-core
Pop-Location
```

Criterion measures both Survival Room observation generation and a representative movement step. Results are machine-specific and are written under `rust/target/criterion/`.

## Local baseline

The latest checked local Windows baseline was captured with the command above on 2026-09-11:

| Benchmark | Criterion estimate |
| --- | --- |
| `survival_room/observation` | 1.5080–1.5582 µs |
| `survival_room/step_move` | 2.7601–2.9022 µs |

These measurements exclude HTTP, rendering, disk persistence, and provider latency. They are a regression reference for this machine, not a portable performance claim.
# Benchmarking protocol

Generalization reports evaluate a fixed provider over explicit train, validation, and test seed lists. Treat the generator configuration and observation mode as experimental inputs, not presentation settings: both are persisted in the immutable experiment manifest and report. Episode exports capture the actual Rust-generated room count and hazard families from each world manifest; split summaries and compatible-report comparisons stratify success rates by each mechanic and by their joint signature. Do not compare a restricted-perception result against an `oracle` result as if they measured the same task.

Provider generalization reports persist both the provider name and its explicit
model identifier when supplied (for example, a Gemini model). For Gemini, an
omitted flag records the configured `GEMINI_MODEL` value or the provider's
`gemini-2.5-flash` default; non-model providers reject `--model`. Each episode
row repeats those labels so exported evidence remains attributable after reports
are split or filtered, and `audit-generalization` rejects a row that disagrees
with the report-level provider or model label.

Before interpreting a report, run `audit-generalization`. It rejects empty or
overlapping seed splits, ambiguous shared versus per-split generator
configuration, and any supplied episode evidence that does not reconstruct the
claimed split summaries.

Pass `--manifest <experiment.experiment.json>` to additionally bind the report
to its immutable experiment ID/fingerprint, engine, provider/model, observation
mode, and explicit seed distribution.

Generated reports include a SHA-256 fingerprint for their canonical shared
generator configuration, or one fingerprint per split when layouts differ.
The audit receipt exposes these identities without requiring a researcher to
visually compare JSON key order.

For a tabular-generalization report, pass its checkpoint to
`audit-generalization --checkpoint <path>` to verify that the file's SHA-256
content fingerprint is the same policy artifact recorded by the report.

Each generated episode retains Rust's world-validation result when its manifest
is available. Split summaries expose how many worlds carried that evidence and
how many passed geometry, spawn, key-reachability, exit-reachability, and full
solvability checks. `audit-generalization` reconstructs this summary from the
episode rows before accepting it, and requires any retained validation block to
match the corresponding Rust world manifest. If that manifest retains a seed or
generator configuration, the audit also binds them to the episode's declared
seed and selected generator settings.

When two compatible reports both retain their per-episode rows,
`compare-generalization` additionally groups the exact shared seeds into paired
outcomes: both policies succeed, only the left succeeds, only the right
succeeds, or neither succeeds. This is descriptive paired evidence for the
fixed seed study, not a claim of statistical significance. When both reports
retain Rust-generated world manifests, comparison also requires the manifest to
match for every paired seed; it will not call different generated worlds a
policy difference. For each split it also reports the exact two-sided binomial
p-value based only on discordant paired outcomes. Interpret that as a compact
fixed-seed comparison statistic, not proof of a general capability difference;
use repeated studies for stronger claims.

## Runtime comparison

Run from the repository root after installing the Python package. Use a dedicated server because the full benchmark creates real runs. For a comparable CPU test, limit OpenBLAS to one thread before launching Python.

```sh
# Bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.benchmark_runtime --server-url http://127.0.0.1:8080 --repeats 7
```

```powershell
# PowerShell
$env:OPENBLAS_NUM_THREADS = "1"
python -m scripts.benchmark_runtime --server-url http://127.0.0.1:8080 --repeats 7
```

Omit `--server-url` to run only the first four CPU workloads. On systems with Make, `make run-release` and `make benchmark-runtime` run the server and the full benchmark in separate terminals.

### Measurements

The table shows median elapsed time per operation across three alternating rounds per checkout. Each round took the median of seven repetitions after warmup. Both revisions ran on the same Linux x86-64 host with Python 3.12.16, NumPy 2.5.5, one OpenBLAS thread, Rust 1.100.1 release builds and `SIM_PERSIST_MODE=step`. The baseline used the same harness and dependencies with the original source on PYTHONPATH. Rerun on the target machine before making capacity estimates.

| Workload | Base b137f35 | Updated | Speedup |
| --- | ---: | ---: | ---: |
| Linear world model fit, 64 transitions, 353 features | 8.378 ms | 1.039 ms | 8.07× |
| MPC decision, 8 actions, 16 rollouts each, horizon 3 | 2.352 ms | 1.019 ms | 2.31× |
| Encode 49 cells, mask and resolve an action | 104.6 µs | 61.0 µs | 1.71× |
| Sample 128 transitions from 4,096 uniformly | 43.8 µs | 32.7 µs | 1.34× |
| Scripted HTTP episode, 25 steps | 79.49 ms | 37.87 ms | 2.10× |
| Export 250 versioned JSONL rows | 49.88 ms | 20.00 ms | 2.49× |

The episode includes client creation, status checks, decision recording, simulation and replay persistence. It excludes server startup, CLI import and dataset export. Export uses ten copies of one episode. The scripted policy escaped the survival room at step 25 with seed 42 in all 54 runs, including warmups and export preparation. Replay contents matched after omitting run and event IDs, timestamps and control statistics. Median replay JSON size fell from 398,360 to 196,529 bytes with compact encoding. Workload sizes, persistence mode, hardware and BLAS threading can change these results. The batched planner trades additional working memory for fewer model calls.

### Compatibility and native execution

New runs advertise `supports_decision_step` when the server accepts `POST /api/runs/{id}/decision-step`. The request uses the existing decision body and returns the usual step result. The server validates the decision and applies its action under one lock with one checkpoint. In this mode `step_latency_ms` includes recording the decision. Older servers and resumed runs use the separate endpoints. The runner never retries an ambiguous combined write.

To run generated worlds in process, activate a Python virtual environment and build the optional extension from the repository root.

```sh
python -m pip install -e ".[native]"
cd rust/crates/sim-py
maturin develop --release --locked
cd ../../..
python -m scripts.bench_throughput --skip-http --steps 1000 --num-envs 8
```

The native benchmark runs wait actions in generated worlds. Its throughput is separate from the scripted HTTP measurement. Use the server for catalog scenarios, browser observation and durable replays.
