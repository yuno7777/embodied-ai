# Changelog

## v2.3.0

### Performance & Throughput Scaling
- Refactored `sim-server` to per-run concurrency (`RwLock<HashMap<Uuid, Arc<Mutex<RunRecord>>>>`), added `SIM_PERSIST_MODE` (`step` | `terminal` | `none`) / `SIM_PERSIST_REPLAYS` + `SIM_RUN_DIR`, and skipped WebSocket payload allocation when no subscribers are connected.
- Wired `n_step`, Factorized NoisyNet exploration, and SLAM count-based `intrinsic_reward_coef` into vectorized `train_dueling_dqn_vec` and `train_masked_ppo_vec`.
- Fixed standalone path resolution in `scripts/bench_throughput.py`.

### Core RL, World Mechanics & Rust Schema Parity
- Added `train-dt` CLI subcommand, RTG-conditioned Decision Transformer evaluation (`--target-return`), and `hierarchical` / `mpc` provider selection across `cli.py` and `evaluator.py`.
- Added `load_cnn_gru_ppo` checkpoint restoration in `embodied_ai/torch_policies.py`.
- Upgraded Rust `multi_key_chain` procedural worlds to generate **3-stage lock chains** (`service_key` → `service_door` → `vault_key` → `vault_door` → `exit_key` → `exit`) for 4–5 room topologies, equipped procedural NPCs with tradeable `"medkit"` inventories, and generalized BFS $L^*$ solvability validation to arbitrary $K$-stage lock chains.
- Added automated Rust ↔ `schemas/*.v1.json` golden key-parity test in `sim-core` closing the Rust ↔ JSON Schema ↔ Python verification triangle.

### Observer UI & Experiment Indexing
- Added interactive **World Generator Studio** (`/worlds`) with live SVG map preview, $L^*$ validation metrics, and JSON config inspection.
- Added curve metric switcher (`Mean return` / `Success rate`), multi-study SVG overlay, and CSV export to `/benchmarks`, plus unified top-level navigation across `/`, `/benchmarks`, `/compare`, and `/worlds`.
- Added zero-dependency SQLite `ExperimentIndexDB` in `embodied_ai/registry.py` and `index-experiments` CLI command.

## v2.2.0

### Core RL, Offline RL & Planning
- Added **Factorized Gaussian NoisyNet** exploration (`noisy_net`, `reset_noise()`, deterministic zero-noise evaluation, full checkpoint save/load) and **n-step TD returns** (`n_step` via `NStepTransitionAccumulator`) to `DuelingDQNPolicy` and `train_dueling_dqn`.
- Wired SLAM count-based **intrinsic exploration bonuses** (`intrinsic_reward_coef`) into `train_dueling_dqn`, `train_masked_ppo`, multi-seed `run_multi_seed_study`, `TrainingExperimentConfig`, and CLI entrypoints.
- Pre-allocated reusable scratch buffers in `ObservationEncoder` to cut per-step allocation overhead while returning caller-safe array copies.
- Added pure-NumPy causal **Decision Transformer** (`DecisionTransformerPolicy`, `train_decision_transformer`) with return-to-go prompting (`act_with_rtg`) and checkpoint round-trip.
- Added budgeted `LLMSubgoalManager` (`max_calls`, `max_tokens`, deterministic fallback to `heuristic_subgoal_manager`) in `embodied_ai/hierarchical.py`.
- Added full PyTorch truncated-BPTT `train_cnn_gru_ppo` (with `bf16`/`fp16` AMP, `GradScaler`, gradient clipping, and peak VRAM telemetry) for the optional `[ml]` extra.

### Authoritative Rust Engine (`sim-core`) & Schemas
- Added **trust-gated NPC item trading** in `Action::Give` (`NpcTradedItem` event, direct transfer when inventory/weight allow or drop at agent's feet when full).
- Added **`multi_key_chain` procedural lock-chain generation** (`service_key` → locked `service_door` → `exit_key` → `exit`) with multi-stage BFS solvability/optimal-step ($L^*$) validation, updated `goal_distance_potential`, JSON/Python schema parity, and `configs/generator/multi-key-chain-v1.json`.
- Built standalone PyO3/Maturin binding crate `rust/crates/sim-py` (`PyEmbodiedEnv`, `PyVecEnv`) and Python `FastEmbodiedEnv`/`FastVecEnv` wrappers alongside `enlite-ai/maze` bridge (`embodied_ai/maze_bridge.py`).

### Observer UI & Developer Tooling
- Added inline SVG **learning curves** (Mean, IQM, and 95% CI band) to `/benchmarks`, **keyboard playback shortcuts** (`Space`, `←`, `→`) to `/compare`, and `directional_fov`/`delayed` mode selectors plus **policy telemetry gauges** to the live Observer.
- Added `scripts/bench_throughput.py`, `scripts/verify_docker_determinism.py`, `Dockerfile`, `docker-compose.yml`, and release wheel workflow (`.github/workflows/release-wheels.yml`).

## Unreleased

- Fixed observations and discovery timestamps omitting additional items on the same cell; closed-container contents remain hidden until opened.
- Made item/door/container progress rewards one-time per entity, added entity-specific milestone steps, and prevented repeated pickup from inflating useful-item counts.
- Added and ran a real-Chrome browser smoke script covering manual control, live updates, event filtering, replay navigation, read-only controls, themes, mobile overflow, and page errors. Uses an isolated browser session without downloading a browser binary.
- Fixed closed freestanding doors allowing movement through them, and unlocked doors incorrectly demanding their configured key. Added a regression covering blocked movement, key-free opening, and traversal.
- Fixed reusable consumables, explicit pickup of colocated items, and inactive hazards incorrectly blocking rest; added regression tests for each case.
- Isolated smoke-test Cargo artifacts from the running development server to avoid Windows executable locks. The smoke command now restores its port environment and working directory and checks control metrics and terminal replay stability.
- Corrected control-time accounting to track wall-clock provider/manual/paused intervals, added per-step engine latency in microseconds, and froze counters at terminal state. Manual observer runs now explicitly identify their controller.
- Made repeated terminal abort/provider-error/stop requests idempotent and rejected pause/resume on completed runs.
- Preserved event types in live and replay views, added combined type/text filtering, retained older replay events, and deduplicated live events by ID.
- Isolated replay playback from live updates and disabled replay mutation controls. Live step broadcasts now include the researcher snapshot so map and vitals update with each action.
- Added typed and toggleable hazards, weighted inventory, flashlight and bandage effects, locked containers, item giving, richer NPC dialogue/trust/patrol behavior, scenario time limits, and explicit reward breakdowns.
- Added coverage, action diversity/repetition, resource efficiency, discovery timing, milestone, carried-weight, and score-component metrics.
- Added cautious and explorer baselines, bounded benchmark concurrency, CSV exports, benchmark comparison, trajectory filtering, replay verification, live-run continuation, provider retry telemetry, and wall-clock/token budgets.
- Expanded the observer with run configuration, service health, richer maps, resource charts, event/replay filtering, a timeline scrubber, export downloads, keyboard controls, responsive layout, and light/dark themes.
- Added safe export serving, strict scenario/action validation, deterministic edge-case tests, and a one-command launcher for three independent local processes.
