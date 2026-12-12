mod journal;
use axum::{
    Json, Router,
    extract::{
        DefaultBodyLimit, Path, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{Method, StatusCode, header::CONTENT_TYPE},
    routing::{get, post},
};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sim_core::{
    Action, Environment, Event, Observation, ObservationMode, RewardConfig, Scenario, StepResult,
    WorldSnapshot,
    generator::{
        WorldDistribution, WorldGenerator, WorldGeneratorConfig, WorldManifest, WorldPartition,
    },
};
use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    path::{Path as FsPath, PathBuf},
    sync::Arc,
    time::Instant,
};
use tokio::sync::{Mutex, RwLock, broadcast};
use tower_http::{cors::CorsLayer, services::ServeDir};
use uuid::Uuid;

struct StrictAction(Action);
impl<'de> serde::Deserialize<'de> for StrictAction {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let object = value
            .as_object()
            .ok_or_else(|| serde::de::Error::custom("action must be a JSON object"))?;
        let action_type = object
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("action type is required"))?;
        let allowed: &[&str] = match action_type {
            "move" => &["type", "direction"],
            "inspect" => &["type", "target_id"],
            "pickup" | "drop" | "use_item" => &["type", "item_id"],
            "open" | "close" => &["type", "target_id"],
            "talk" => &["type", "target_id", "message"],
            "give" => &["type", "target_id", "item_id"],
            "wait" | "rest" => &["type"],
            _ => return Err(serde::de::Error::custom("unknown action type")),
        };
        if let Some(field) = object
            .keys()
            .find(|field| !allowed.contains(&field.as_str()))
        {
            return Err(serde::de::Error::custom(format!(
                "unknown action field: {field}"
            )));
        }
        for field in ["target_id", "item_id"] {
            if object
                .get(field)
                .and_then(serde_json::Value::as_str)
                .is_some_and(|value| value.chars().count() > 128)
            {
                return Err(serde::de::Error::custom(format!(
                    "{field} must be at most 128 characters"
                )));
            }
        }
        if object
            .get("message")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| value.chars().count() > 500)
        {
            return Err(serde::de::Error::custom(
                "message must be at most 500 characters",
            ));
        }
        serde_json::from_value(value)
            .map(Self)
            .map_err(serde::de::Error::custom)
    }
}

struct RunRecord {
    journal: Option<journal::Cursor>,
    env: Environment,
    /// The exact generated input world, when this run did not come from the catalog.
    /// Keeping it alongside live state makes a replay self-contained.
    world_manifest: Option<WorldManifest>,
    paused: bool,
    history: Vec<WorldSnapshot>,
    observations: Vec<Observation>,
    decisions: Vec<DecisionRecord>,
    actions: Vec<Action>,
    control: ControlStats,
    controller: Controller,
    control_phase: ControlPhase,
    control_since: Instant,
}
#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Controller {
    #[default]
    Provider,
    Manual,
}
#[derive(Clone, Copy)]
enum ControlPhase {
    Provider,
    Manual,
    Paused,
    Finished,
}
impl From<Controller> for ControlPhase {
    fn from(controller: Controller) -> Self {
        match controller {
            Controller::Provider => Self::Provider,
            Controller::Manual => Self::Manual,
        }
    }
}
impl RunRecord {
    fn control_snapshot_at(&self, now: Instant) -> ControlStats {
        self.control_since_index(now, 0)
    }
    fn control_since_index(&self, now: Instant, start: usize) -> ControlStats {
        let mut control = ControlStats {
            simulation_latency_us: self.control.simulation_latency_us[start..].to_vec(),
            ..self.control
        };
        let elapsed = now
            .saturating_duration_since(self.control_since)
            .as_millis() as u64;
        let counter = match self.control_phase {
            ControlPhase::Provider => &mut control.provider_control_ms,
            ControlPhase::Manual => &mut control.manual_control_ms,
            ControlPhase::Paused => &mut control.paused_ms,
            ControlPhase::Finished => return control,
        };
        *counter = counter.saturating_add(elapsed);
        control
    }
    fn control_snapshot(&self) -> ControlStats {
        self.control_snapshot_at(Instant::now())
    }
    fn transition_control_at(&mut self, phase: ControlPhase, now: Instant) {
        self.control = self.control_snapshot_at(now);
        self.control_phase = phase;
        self.control_since = now;
    }
    fn transition_control(&mut self, phase: ControlPhase) {
        self.transition_control_at(phase, Instant::now());
    }
}
#[derive(Serialize)]
struct RunStatus {
    paused: bool,
    done: bool,
    terminal_reason: Option<String>,
    step: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PersistMode {
    Journal,
    Step,
    Terminal,
    None,
}
impl PersistMode {
    fn from_env() -> Self {
        if let Ok(raw) = std::env::var("SIM_PERSIST_REPLAYS") {
            let lower = raw.trim().to_ascii_lowercase();
            if matches!(lower.as_str(), "0" | "false" | "no" | "off" | "none") {
                return Self::None;
            }
        }
        if let Ok(raw) = std::env::var("SIM_PERSIST_MODE") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "false" | "0" => return Self::None,
                "journal" => return Self::Journal,
                "terminal" | "end" => return Self::Terminal,
                _ => return Self::Step,
            }
        }
        Self::Step
    }
    fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Journal => "journal",
            Self::Terminal => "terminal",
            Self::None => "none",
        }
    }
}
fn default_run_dir() -> PathBuf {
    std::env::var_os("SIM_RUN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../data/runs"))
}
#[derive(Clone)]
struct AppState {
    completed: Arc<Mutex<VecDeque<Uuid>>>,
    completed_limit: Option<usize>,
    runs: Arc<RwLock<HashMap<Uuid, Arc<Mutex<RunRecord>>>>>,
    updates: broadcast::Sender<(Uuid, String)>,
    persist_mode: PersistMode,
    run_dir: PathBuf,
}
impl Default for AppState {
    fn default() -> Self {
        let mut state = Self::with_config(PersistMode::from_env(), default_run_dir());
        state.completed_limit = std::env::var("SIM_MAX_COMPLETED_RUNS")
            .ok()
            .and_then(|s| s.parse().ok());
        state
    }
}
impl AppState {
    fn with_config(persist_mode: PersistMode, run_dir: PathBuf) -> Self {
        let (updates, _) = broadcast::channel(128);
        Self {
            runs: Arc::default(),
            completed: Arc::default(),
            completed_limit: None,
            updates,
            persist_mode,
            run_dir,
        }
    }
    async fn get_run(&self, id: Uuid) -> Option<Arc<Mutex<RunRecord>>> {
        self.runs.read().await.get(&id).cloned()
    }
    async fn persist_record(&self, run: &mut RunRecord, is_terminal: bool) -> Result<(), String> {
        let id = run.env.run_id;
        match self.persist_mode {
            PersistMode::None => (),
            PersistMode::Terminal if !is_terminal => (),
            PersistMode::Journal if !is_terminal && run.journal.is_some() => {
                journal::append(&self.run_dir, run, run.journal.unwrap())?;
                run.journal = Some(journal::Cursor::current(run));
            }
            _ => {
                persist_to(
                    &self.run_dir,
                    PersistenceInput {
                        env: &run.env,
                        world_manifest: run.world_manifest.as_ref(),
                        timeline: &run.history,
                        observations: &run.observations,
                        decisions: &run.decisions,
                        actions: &run.actions,
                        control: run.control_snapshot(),
                    },
                )?;
                if self.persist_mode == PersistMode::Journal {
                    if is_terminal {
                        // The terminal snapshot takes precedence even after a crash here.
                        let _ =
                            std::fs::remove_file(self.run_dir.join(format!("{id}.delta.jsonl")));
                    } else {
                        run.journal = Some(journal::Cursor::current(run));
                    }
                }
            }
        }
        // Evict only after the configured persistence action has succeeded.
        if is_terminal && let Some(limit) = self.completed_limit {
            let mut queue = self.completed.lock().await;
            queue.push_back(id);
            if queue.len() > limit
                && let Some(expired) = queue.pop_front()
            {
                self.runs.write().await.remove(&expired);
            }
        }
        Ok(())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateRun {
    scenario_id: Option<String>,
    generated_world: Option<GenerateWorld>,
    seed: Option<u64>,
    max_steps: Option<u32>,
    observation_mode: Option<ObservationMode>,
    reward_config: Option<RewardConfig>,
    #[serde(default)]
    controller: Controller,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateWorld {
    seed: u64,
    #[serde(default)]
    config: WorldGeneratorConfig,
    /// Optional assertion that this seed belongs to the named built-in split.
    /// Custom experiment splits remain manifest-defined rather than coerced
    /// into the built-in distribution.
    partition: Option<WorldPartition>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StopRun {
    reason: StopReason,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum StopReason {
    ClientTimeout,
    TokenBudgetExhausted,
}
#[derive(Clone, Serialize, Deserialize)]
struct TokenUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    total_tokens: Option<u64>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlannerMetadata {
    name: String,
    expanded_nodes: Option<u32>,
    planning_time_ms: Option<f64>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentMetadata {
    confidence: Option<f64>,
    value_estimate: Option<f64>,
    policy_entropy: Option<f64>,
    planner: Option<PlannerMetadata>,
}
#[derive(Clone, Serialize, Deserialize)]
struct DecisionRecord {
    step: u32,
    action: Action,
    decision_summary: String,
    provider: String,
    model: Option<String>,
    latency_ms: Option<u64>,
    #[serde(default)]
    token_usage: Option<TokenUsage>,
    #[serde(default)]
    agent_metadata: Option<AgentMetadata>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecisionInput {
    action: StrictAction,
    decision_summary: String,
    provider: String,
    model: Option<String>,
    latency_ms: Option<u64>,
    token_usage: Option<TokenUsage>,
    agent_metadata: Option<AgentMetadata>,
}
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct ControlStats {
    paused_ms: u64,
    provider_control_ms: u64,
    manual_control_ms: u64,
    provider_steps: u32,
    manual_steps: u32,
    simulation_latency_us: Vec<u64>,
}
#[derive(serde::Serialize, serde::Deserialize)]
struct ReplayData<'a> {
    /// Schema version for durable replay files and the replay HTTP response.
    #[serde(default = "default_replay_version")]
    replay_version: u32,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    scenario_id: String,
    #[serde(default)]
    scenario_version: u32,
    #[serde(default)]
    max_steps: u32,
    #[serde(default)]
    observation_mode: ObservationMode,
    #[serde(default)]
    engine_version: String,
    /// Present for procedural episodes so they can be replayed after catalog changes.
    #[serde(default)]
    world_manifest: Option<WorldManifest>,
    #[serde(default)]
    reward_config: RewardConfig,
    snapshot: Cow<'a, WorldSnapshot>,
    events: Cow<'a, [Event]>,
    #[serde(default)]
    timeline: Cow<'a, [WorldSnapshot]>,
    #[serde(default)]
    observations: Cow<'a, [Observation]>,
    #[serde(default)]
    decisions: Cow<'a, [DecisionRecord]>,
    #[serde(default)]
    actions: Cow<'a, [Action]>,
    #[serde(default)]
    control: ControlStats,
}

// Deserialization owns the history. A checkpoint borrows it while holding the run lock.
type Replay = ReplayData<'static>;

const REPLAY_VERSION: u32 = 1;

fn default_replay_version() -> u32 {
    REPLAY_VERSION
}

struct PersistenceInput<'a> {
    env: &'a Environment,
    world_manifest: Option<&'a WorldManifest>,
    timeline: &'a [WorldSnapshot],
    observations: &'a [Observation],
    decisions: &'a [DecisionRecord],
    actions: &'a [Action],
    control: ControlStats,
}

#[derive(Serialize)]
struct BenchmarkSummary {
    total_runs: usize,
    completed_runs: usize,
    escaped_runs: usize,
    success_rate: f64,
    mean_steps: f64,
    mean_simulated_time: f64,
    mean_normalized_score: f64,
    mean_final_health: f64,
    mean_invalid_actions: f64,
    mean_hazard_damage: f64,
    total_provider_calls: usize,
    mean_provider_latency_ms: Option<f64>,
    total_input_tokens: Option<u64>,
    total_output_tokens: Option<u64>,
}

impl<'a> PersistenceInput<'a> {
    fn into_replay(self) -> ReplayData<'a> {
        ReplayData {
            replay_version: REPLAY_VERSION,
            seed: self.env.seed,
            scenario_id: self.env.scenario.id.clone(),
            scenario_version: self.env.scenario.version,
            max_steps: self.env.scenario.max_steps,
            observation_mode: self.env.observation_mode,
            engine_version: "rust-v1".into(),
            world_manifest: self.world_manifest.cloned(),
            reward_config: self.env.reward_config.clone(),
            snapshot: self
                .timeline
                .last()
                .map(Cow::Borrowed)
                .unwrap_or_else(|| Cow::Owned(self.env.snapshot())),
            events: Cow::Borrowed(&self.env.events),
            timeline: Cow::Borrowed(self.timeline),
            observations: Cow::Borrowed(self.observations),
            decisions: Cow::Borrowed(self.decisions),
            actions: Cow::Borrowed(self.actions),
            control: self.control,
        }
    }
}

fn bundled_scenario() -> Scenario {
    serde_json::from_str(include_str!(
        "../../../../scenarios/survival_room/scenario.rust.json"
    ))
    .expect("bundled scenario is valid")
}
fn scenario_directory() -> PathBuf {
    std::env::var_os("SIM_SCENARIO_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../scenarios"))
}
fn scenario_catalog_from(root: &FsPath) -> Result<Vec<Scenario>, String> {
    let entries = std::fs::read_dir(root).map_err(|error| error.to_string())?;
    let mut scenarios = entries
        .flatten()
        .filter_map(|entry| {
            entry
                .file_type()
                .ok()
                .filter(|kind| kind.is_dir())
                .map(|_| entry.path())
        })
        .filter_map(|directory| std::fs::read(directory.join("scenario.rust.json")).ok())
        .map(|raw| serde_json::from_slice::<Scenario>(&raw).map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    for configured in &scenarios {
        configured.validate().map_err(|error| error.to_string())?;
    }
    scenarios.sort_by(|left, right| left.id.cmp(&right.id));
    if scenarios.is_empty() {
        return Err("scenario catalog is empty".into());
    }
    Ok(scenarios)
}
fn scenario_catalog() -> Vec<Scenario> {
    scenario_catalog_from(&scenario_directory()).unwrap_or_else(|_| vec![bundled_scenario()])
}
fn scenario() -> Scenario {
    scenario_catalog()
        .into_iter()
        .find(|configured| configured.id == "survival_room")
        .unwrap_or_else(bundled_scenario)
}
fn persist_to(directory: &FsPath, input: PersistenceInput<'_>) -> Result<(), String> {
    std::fs::create_dir_all(directory)
        .map_err(|error| format!("cannot create replay directory: {error}"))?;
    let id = input.env.run_id;
    let mut records = Vec::new();
    for event in &input.env.events {
        serde_json::to_writer(&mut records, event)
            .map_err(|error| format!("cannot serialize event log: {error}"))?;
        records.push(b'\n');
    }
    std::fs::write(directory.join(format!("{id}.jsonl")), records)
        .map_err(|error| format!("cannot write event log: {error}"))?;
    let encoded = serde_json::to_vec(&input.into_replay())
        .map_err(|error| format!("cannot serialize replay: {error}"))?;
    let pending = directory.join(format!("{id}.replay.tmp"));
    std::fs::write(&pending, encoded)
        .and_then(|_| std::fs::rename(&pending, directory.join(format!("{id}.replay.json"))))
        .map_err(|error| format!("cannot write replay: {error}"))?;
    Ok(())
}
fn persistence_error(error: String) -> (StatusCode, String) {
    tracing::error!(%error, "replay persistence failed");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        "replay persistence failed".into(),
    )
}
fn saved_replay_in(directory: &FsPath, id: Uuid) -> Option<Replay> {
    let path = directory.join(format!("{id}.replay.json"));
    std::fs::read(path)
        .ok()
        .and_then(|raw| serde_json::from_slice(&raw).ok())
        .and_then(|replay| journal::recover(directory, replay))
}
fn saved_replays_in(directory: &FsPath) -> Vec<Replay> {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return vec![];
    };
    entries
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .ends_with(".replay.json")
        })
        .filter_map(|entry| std::fs::read(entry.path()).ok())
        .filter_map(|raw| serde_json::from_slice(&raw).ok())
        .filter_map(|r| journal::recover(directory, r))
        .collect()
}
async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "protocol_version": 1,
        "engine": "rust",
        "persist_mode": state.persist_mode.as_str(),
        "max_completed_runs":state.completed_limit,
    }))
}
async fn scenarios() -> Json<Vec<Scenario>> {
    Json(scenario_catalog())
}
async fn scenario_by_id(Path(id): Path<String>) -> Result<Json<Scenario>, StatusCode> {
    scenario_catalog()
        .into_iter()
        .find(|configured| configured.id == id)
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}
async fn generate_world(
    Json(request): Json<GenerateWorld>,
) -> Result<Json<WorldManifest>, (StatusCode, String)> {
    validate_requested_partition(&request).map_err(|message| (StatusCode::BAD_REQUEST, message))?;
    let generator = WorldGenerator::new(request.config)
        .map_err(|error| (StatusCode::BAD_REQUEST, error.to_string()))?;
    generator
        .generate(request.seed)
        .map(Json)
        .map_err(|error| (StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))
}
fn validate_requested_partition(request: &GenerateWorld) -> Result<(), String> {
    let Some(partition) = request.partition else {
        return Ok(());
    };
    if WorldDistribution::default().contains(partition, request.seed) {
        Ok(())
    } else {
        Err(format!(
            "seed {} is not in the requested built-in world partition",
            request.seed
        ))
    }
}
async fn world_partition(Path(seed): Path<u64>) -> Result<Json<WorldPartition>, StatusCode> {
    let distribution = WorldDistribution::default();
    [
        WorldPartition::Train,
        WorldPartition::Validation,
        WorldPartition::Test,
    ]
    .into_iter()
    .find(|partition| distribution.contains(*partition, seed))
    .map(Json)
    .ok_or(StatusCode::NOT_FOUND)
}
async fn create(
    State(state): State<AppState>,
    body: Option<Json<CreateRun>>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, String)> {
    let request = body.map(|body| body.0).unwrap_or(CreateRun {
        scenario_id: None,
        generated_world: None,
        seed: None,
        max_steps: None,
        observation_mode: None,
        reward_config: None,
        controller: Controller::Provider,
    });
    if request.scenario_id.is_some() && request.generated_world.is_some() {
        return Err((
            StatusCode::BAD_REQUEST,
            "choose either scenario_id or generated_world".into(),
        ));
    }
    let generated_manifest = request
        .generated_world
        .as_ref()
        .map(|generated| {
            validate_requested_partition(generated)
                .map_err(|message| (StatusCode::BAD_REQUEST, message))?;
            WorldGenerator::new(generated.config.clone())
                .and_then(|generator| generator.generate(generated.seed))
                .map_err(|error| (StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))
        })
        .transpose()?;
    let mut configured_scenario = match generated_manifest.as_ref() {
        Some(manifest) => manifest.scenario.clone(),
        None => match request.scenario_id.as_deref() {
            Some(id) => scenario_catalog()
                .into_iter()
                .find(|configured| configured.id == id)
                .ok_or_else(|| (StatusCode::BAD_REQUEST, format!("unknown scenario: {id}")))?,
            None => scenario(),
        },
    };
    if let Some(max_steps) = request.max_steps {
        configured_scenario.max_steps = max_steps;
    }
    let reward_config = request.reward_config.unwrap_or_default();
    let env = Environment::new_with_reward_config(
        configured_scenario,
        request.seed.unwrap_or(42),
        request.observation_mode.unwrap_or_default(),
        reward_config.clone(),
    )
    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    let id = env.run_id;
    let observation = env.observe();
    let snapshot = env.snapshot();
    state.runs.write().await.insert(
        id,
        Arc::new(Mutex::new(RunRecord {
            journal: None,
            env,
            world_manifest: generated_manifest.clone(),
            paused: false,
            history: vec![snapshot.clone()],
            observations: vec![observation.clone()],
            decisions: vec![],
            actions: vec![],
            control: ControlStats::default(),
            controller: request.controller,
            control_phase: request.controller.into(),
            control_since: Instant::now(),
        })),
    );
    if state.updates.receiver_count() > 0 {
        let _ = state.updates.send((
            id,
            serde_json::json!({"type":"run_created","snapshot":snapshot.clone()}).to_string(),
        ));
    }
    Ok((
        StatusCode::CREATED,
        Json(
            serde_json::json!({"run_id":id,"observation":observation,"snapshot":snapshot,"world_manifest":generated_manifest,"reward_config":reward_config,"supports_decision_step":true}),
        ),
    ))
}
async fn runs(State(state): State<AppState>) -> Json<Vec<WorldSnapshot>> {
    let handles: Vec<Arc<Mutex<RunRecord>>> = state.runs.read().await.values().cloned().collect();
    let mut out = Vec::with_capacity(handles.len());
    for handle in handles {
        out.push(handle.lock().await.env.snapshot());
    }
    Json(out)
}
async fn snapshot(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<WorldSnapshot>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let run = handle.lock().await;
    Ok(Json(run.env.snapshot()))
}
async fn run_status(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<RunStatus>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let run = handle.lock().await;
    Ok(Json(RunStatus {
        paused: run.paused,
        done: run.env.done,
        terminal_reason: run.env.terminal_reason.clone(),
        step: run.env.step,
    }))
}
async fn observation(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<Observation>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let run = handle.lock().await;
    Ok(Json(run.env.observe()))
}
async fn events(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<Vec<Event>>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let run = handle.lock().await;
    Ok(Json(run.env.events.clone()))
}
async fn replay(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<Replay>, StatusCode> {
    let current = if let Some(handle) = state.get_run(id).await {
        let r = handle.lock().await;
        Some(Replay {
            replay_version: REPLAY_VERSION,
            seed: r.env.seed,
            scenario_id: r.env.scenario.id.clone(),
            scenario_version: r.env.scenario.version,
            max_steps: r.env.scenario.max_steps,
            observation_mode: r.env.observation_mode,
            engine_version: "rust-v1".into(),
            world_manifest: r.world_manifest.clone(),
            reward_config: r.env.reward_config.clone(),
            snapshot: Cow::Owned(r.env.snapshot()),
            events: Cow::Owned(r.env.events.clone()),
            timeline: Cow::Owned(r.history.clone()),
            observations: Cow::Owned(r.observations.clone()),
            decisions: Cow::Owned(r.decisions.clone()),
            actions: Cow::Owned(r.actions.clone()),
            control: r.control_snapshot(),
        })
    } else {
        None
    };
    current
        .or_else(|| saved_replay_in(&state.run_dir, id))
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}
async fn restore_replay(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<(StatusCode, Json<serde_json::Value>), (StatusCode, String)> {
    let saved = saved_replay_in(&state.run_dir, id)
        .ok_or((StatusCode::NOT_FOUND, "replay not found".into()))?;
    let generated_manifest = saved.world_manifest.clone();
    let mut configured = match generated_manifest.as_ref() {
        Some(manifest) => {
            manifest
                .scenario
                .validate()
                .map_err(|error| (StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))?;
            if saved.scenario_id != manifest.scenario.id
                || saved.scenario_version != manifest.scenario.version
            {
                return Err((
                    StatusCode::CONFLICT,
                    "replay metadata does not match its generated world manifest".into(),
                ));
            }
            manifest.scenario.clone()
        }
        None => {
            let configured = scenario();
            if saved.scenario_id != configured.id || saved.scenario_version != configured.version {
                return Err((
                    StatusCode::CONFLICT,
                    "replay scenario version does not match the loaded scenario".into(),
                ));
            }
            configured
        }
    };
    if saved.snapshot.done {
        return Err((
            StatusCode::CONFLICT,
            "terminal replays cannot be resumed".into(),
        ));
    }
    if saved.actions.len() != saved.snapshot.step as usize {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "replay lacks a complete structured action stream".into(),
        ));
    }
    if saved.max_steps > 0 {
        configured.max_steps = saved.max_steps;
    }
    let mut env = Environment::new_with_reward_config(
        configured,
        saved.seed,
        saved.observation_mode,
        saved.reward_config.clone(),
    )
    .map_err(|error| (StatusCode::UNPROCESSABLE_ENTITY, error.to_string()))?;
    let mut history = vec![env.snapshot()];
    let mut observations = vec![env.observe()];
    for action in saved.actions.iter() {
        let result = env.step(action.clone());
        history.push(env.snapshot());
        observations.push(result.observation);
    }
    let mut rebuilt = serde_json::to_value(env.snapshot()).unwrap_or_default();
    let mut expected = serde_json::to_value(&saved.snapshot).unwrap_or_default();
    rebuilt.as_object_mut().map(|value| value.remove("run_id"));
    expected.as_object_mut().map(|value| value.remove("run_id"));
    fn normalize_floats(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Number(number) if !number.is_i64() && !number.is_u64() => {
                if let Some(float) = number.as_f64() {
                    *value = serde_json::json!((float * 1_000_000_000.0).round() / 1_000_000_000.0);
                }
            }
            serde_json::Value::Array(values) => values.iter_mut().for_each(normalize_floats),
            serde_json::Value::Object(values) => values.values_mut().for_each(normalize_floats),
            _ => {}
        }
    }
    normalize_floats(&mut rebuilt);
    normalize_floats(&mut expected);
    if rebuilt != expected {
        return Err((
            StatusCode::CONFLICT,
            "replay action stream does not reconstruct its final snapshot".into(),
        ));
    }
    let new_id = env.run_id;
    let snapshot = env.snapshot();
    let observation = env.observe();
    let record = RunRecord {
        journal: None,
        env,
        world_manifest: generated_manifest.clone(),
        paused: false,
        history,
        observations,
        decisions: saved.decisions.into_owned(),
        actions: saved.actions.into_owned(),
        control: saved.control,
        controller: Controller::Provider,
        control_phase: ControlPhase::Provider,
        control_since: Instant::now(),
    };
    state
        .runs
        .write()
        .await
        .insert(new_id, Arc::new(Mutex::new(record)));
    Ok((
        StatusCode::CREATED,
        Json(serde_json::json!({
            "run_id":new_id,
            "restored_from":id,
            "snapshot":snapshot,
            "observation":observation,
            "seed":saved.seed,
            "scenario_id":saved.scenario_id,
            "scenario_version":saved.scenario_version,
            "max_steps":saved.max_steps,
            "observation_mode":saved.observation_mode,
            "engine_version":saved.engine_version,
            "world_manifest":generated_manifest,
            "reward_config":saved.reward_config,
        })),
    ))
}
async fn archived_replays(State(state): State<AppState>) -> Json<Vec<Replay>> {
    Json(saved_replays_in(&state.run_dir))
}
async fn benchmarks(State(state): State<AppState>) -> Json<BenchmarkSummary> {
    let handles: Vec<Arc<Mutex<RunRecord>>> = state.runs.read().await.values().cloned().collect();
    let mut records = HashMap::with_capacity(handles.len());
    for handle in handles {
        let run = handle.lock().await;
        let snapshot = run.env.snapshot();
        records.insert(snapshot.run_id, (snapshot, run.decisions.clone()));
    }
    for replay in saved_replays_in(&state.run_dir) {
        records
            .entry(replay.snapshot.run_id)
            .or_insert((replay.snapshot.into_owned(), replay.decisions.into_owned()));
    }
    let total_runs = records.len();
    let completed = records
        .into_values()
        .filter(|(snapshot, _)| snapshot.done)
        .collect::<Vec<_>>();
    let count = completed.len() as f64;
    let average = |value: fn(&WorldSnapshot) -> f64| {
        if completed.is_empty() {
            0.0
        } else {
            completed
                .iter()
                .map(|(snapshot, _)| value(snapshot))
                .sum::<f64>()
                / count
        }
    };
    let escaped_runs = completed
        .iter()
        .filter(|(snapshot, _)| snapshot.terminal_reason.as_deref() == Some("escaped"))
        .count();
    let decisions = completed
        .iter()
        .flat_map(|(_, decisions)| decisions)
        .collect::<Vec<_>>();
    let latencies = decisions
        .iter()
        .filter_map(|decision| decision.latency_ms)
        .collect::<Vec<_>>();
    let token_total = |extract: fn(&TokenUsage) -> Option<u64>| {
        let values = decisions
            .iter()
            .filter_map(|decision| decision.token_usage.as_ref().and_then(extract))
            .collect::<Vec<_>>();
        (!values.is_empty()).then(|| values.into_iter().sum())
    };
    Json(BenchmarkSummary {
        total_runs,
        completed_runs: completed.len(),
        escaped_runs,
        success_rate: if completed.is_empty() {
            0.0
        } else {
            escaped_runs as f64 / count
        },
        mean_steps: average(|snapshot| snapshot.step as f64),
        mean_simulated_time: average(|snapshot| snapshot.metrics.simulated_time as f64),
        mean_normalized_score: average(|snapshot| snapshot.metrics.normalized_score),
        mean_final_health: average(|snapshot| snapshot.metrics.final_health as f64),
        mean_invalid_actions: average(|snapshot| snapshot.metrics.invalid_actions as f64),
        mean_hazard_damage: average(|snapshot| snapshot.metrics.hazard_damage_taken as f64),
        total_provider_calls: decisions.len(),
        mean_provider_latency_ms: (!latencies.is_empty()).then(|| {
            latencies.iter().map(|latency| *latency as f64).sum::<f64>() / latencies.len() as f64
        }),
        total_input_tokens: token_total(|usage| usage.input_tokens),
        total_output_tokens: token_total(|usage| usage.output_tokens),
    })
}
async fn pause(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    if run.env.done {
        return Err(StatusCode::CONFLICT);
    }
    if !run.paused {
        run.transition_control(ControlPhase::Paused);
    }
    run.paused = true;
    if state.updates.receiver_count() > 0 {
        let _ = state
            .updates
            .send((id, serde_json::json!({"type":"run_paused"}).to_string()));
    }
    Ok(Json(serde_json::json!({"paused":true})))
}
async fn resume(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<serde_json::Value>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    if run.env.done {
        return Err(StatusCode::CONFLICT);
    }
    if run.paused {
        let phase = run.controller.into();
        run.transition_control(phase);
    }
    run.paused = false;
    if state.updates.receiver_count() > 0 {
        let _ = state
            .updates
            .send((id, serde_json::json!({"type":"run_resumed"}).to_string()));
    }
    Ok(Json(serde_json::json!({"paused":false})))
}
async fn abort(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<WorldSnapshot>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    if run.env.done {
        return Ok(Json(run.env.snapshot()));
    }
    run.transition_control(ControlPhase::Finished);
    run.env
        .interrupt("aborted", "Run was aborted by the researcher.");
    let snapshot = run.env.snapshot();
    let observation = run.env.observe();
    run.history.push(snapshot.clone());
    run.observations.push(observation);
    state
        .persist_record(&mut run, true)
        .await
        .map_err(|error| persistence_error(error).0)?;
    if state.updates.receiver_count() > 0 {
        let _ = state.updates.send((
            id,
            serde_json::json!({"type":"run_completed","snapshot":snapshot.clone()}).to_string(),
        ));
    }
    Ok(Json(snapshot))
}
async fn provider_error(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
) -> Result<Json<WorldSnapshot>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    if run.env.done {
        return Ok(Json(run.env.snapshot()));
    }
    run.transition_control(ControlPhase::Finished);
    run.env.interrupt(
        "provider_error",
        "The provider became unavailable; partial run state was preserved.",
    );
    let snapshot = run.env.snapshot();
    let observation = run.env.observe();
    run.history.push(snapshot.clone());
    run.observations.push(observation);
    state
        .persist_record(&mut run, true)
        .await
        .map_err(|error| persistence_error(error).0)?;
    if state.updates.receiver_count() > 0 {
        let _ = state.updates.send((
            id,
            serde_json::json!({"type":"run_completed","snapshot":snapshot.clone()}).to_string(),
        ));
    }
    Ok(Json(snapshot))
}
async fn stop_run(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
    Json(input): Json<StopRun>,
) -> Result<Json<WorldSnapshot>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    let (reason, message) = match input.reason {
        StopReason::ClientTimeout => (
            "client_timeout",
            "The orchestration wall-clock time budget was exhausted.",
        ),
        StopReason::TokenBudgetExhausted => (
            "token_budget_exhausted",
            "The provider token budget was exhausted.",
        ),
    };
    if run.env.done {
        return Ok(Json(run.env.snapshot()));
    }
    run.transition_control(ControlPhase::Finished);
    run.env.interrupt(reason, message);
    let snapshot = run.env.snapshot();
    let observation = run.env.observe();
    run.history.push(snapshot.clone());
    run.observations.push(observation);
    state
        .persist_record(&mut run, true)
        .await
        .map_err(|error| persistence_error(error).0)?;
    if state.updates.receiver_count() > 0 {
        let _ = state.updates.send((
            id,
            serde_json::json!({"type":"run_completed","snapshot":snapshot.clone()}).to_string(),
        ));
    }
    Ok(Json(snapshot))
}
fn validate_decision(input: &DecisionInput) -> Result<(), (StatusCode, String)> {
    if input.decision_summary.chars().count() > 500 {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "decision_summary must be at most 500 characters".into(),
        ));
    }
    if input.provider.chars().count() > 128
        || input
            .model
            .as_ref()
            .is_some_and(|model| model.chars().count() > 128)
    {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "provider and model must be at most 128 characters".into(),
        ));
    }
    if let Some(metadata) = &input.agent_metadata {
        let finite = [
            metadata.confidence,
            metadata.value_estimate,
            metadata.policy_entropy,
        ]
        .into_iter()
        .flatten()
        .all(f64::is_finite);
        let confidence_valid = metadata
            .confidence
            .is_none_or(|value| (0.0..=1.0).contains(&value));
        let entropy_valid = metadata.policy_entropy.is_none_or(|value| value >= 0.0);
        let planner_valid = metadata.planner.as_ref().is_none_or(|planner| {
            !planner.name.is_empty()
                && planner.name.chars().count() <= 128
                && planner
                    .planning_time_ms
                    .is_none_or(|value| value.is_finite() && value >= 0.0)
        });
        if !finite || !confidence_valid || !entropy_valid || !planner_valid {
            return Err((
                StatusCode::UNPROCESSABLE_ENTITY,
                "agent_metadata contains invalid bounded telemetry".into(),
            ));
        }
    }
    Ok(())
}

fn decision_record(input: DecisionInput, step: u32) -> DecisionRecord {
    DecisionRecord {
        step,
        action: input.action.0,
        decision_summary: input.decision_summary,
        provider: input.provider,
        model: input.model,
        latency_ms: input.latency_ms,
        token_usage: input.token_usage,
        agent_metadata: input.agent_metadata,
    }
}

async fn record_decision(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
    Json(input): Json<DecisionInput>,
) -> Result<Json<DecisionRecord>, (StatusCode, String)> {
    validate_decision(&input)?;
    let handle = state
        .get_run(id)
        .await
        .ok_or((StatusCode::NOT_FOUND, "run not found".into()))?;
    let mut run = handle.lock().await;
    if run.env.done {
        return Err((StatusCode::CONFLICT, "run is terminal".into()));
    }
    let decision = decision_record(input, run.env.step.saturating_add(1));
    run.decisions.push(decision.clone());
    state
        .persist_record(&mut run, false)
        .await
        .map_err(persistence_error)?;
    if state.updates.receiver_count() > 0 {
        let _ = state.updates.send((
            id,
            serde_json::json!({"type":"agent_decision","decision":decision}).to_string(),
        ));
    }
    Ok(Json(decision))
}
// One lock and one checkpoint per provider action. Keep the separate endpoints
// for interactive clients which display a decision before applying it.
async fn decision_step(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
    Json(input): Json<DecisionInput>,
) -> Result<Json<StepResult>, StatusCode> {
    validate_decision(&input).map_err(|(status, _)| status)?;
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    if run.paused || run.env.done {
        return Err(StatusCode::CONFLICT);
    }
    let decision = decision_record(input, run.env.step.saturating_add(1));
    let action = decision.action.clone();
    run.decisions.push(decision);
    apply_step(&state, &mut run, action, true).await
}

async fn step(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
    Json(StrictAction(action)): Json<StrictAction>,
) -> Result<Json<StepResult>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    if run.paused || run.env.done {
        return Err(StatusCode::CONFLICT);
    };
    apply_step(&state, &mut run, action, false).await
}

async fn apply_step(
    state: &AppState,
    run: &mut RunRecord,
    action: Action,
    has_decision: bool,
) -> Result<Json<StepResult>, StatusCode> {
    let id = run.env.run_id;
    let control_started = Instant::now();
    run.actions.push(action.clone());
    let result = run.env.step(action);
    run.control
        .simulation_latency_us
        .push(control_started.elapsed().as_micros() as u64);
    match run.controller {
        Controller::Provider => run.control.provider_steps += 1,
        Controller::Manual => run.control.manual_steps += 1,
    }
    if run.env.done {
        run.transition_control(ControlPhase::Finished);
    }
    let snapshot_needed =
        state.persist_mode != PersistMode::None || state.updates.receiver_count() > 0;
    if snapshot_needed {
        let snap = run.env.snapshot();
        run.history.push(snap);
        run.observations.push(result.observation.clone());
    }
    let is_terminal = run.env.done;
    state
        .persist_record(run, is_terminal)
        .await
        .map_err(|error| persistence_error(error).0)?;
    if snapshot_needed && state.updates.receiver_count() > 0 {
        if has_decision {
            let _ = state.updates.send((
                id,
                serde_json::json!({"type":"agent_decision","decision":run.decisions.last()})
                    .to_string(),
            ));
        }
        let snap = run.history.last().expect("snapshot just recorded");
        let _ = state.updates.send((
            id,
            serde_json::json!({"type":"simulation_event","result":result,"snapshot":snap})
                .to_string(),
        ));
    }
    Ok(Json(result))
}
async fn manual_step(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
    Json(StrictAction(action)): Json<StrictAction>,
) -> Result<Json<StepResult>, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let mut run = handle.lock().await;
    if !run.paused || run.env.done {
        return Err(StatusCode::CONFLICT);
    }
    run.transition_control(ControlPhase::Manual);
    let control_started = Instant::now();
    run.actions.push(action.clone());
    let result = run.env.step(action);
    run.control
        .simulation_latency_us
        .push(control_started.elapsed().as_micros() as u64);
    if run.env.done {
        run.transition_control(ControlPhase::Finished);
    }
    run.control.manual_steps += 1;
    let snap = run.env.snapshot();
    run.history.push(snap.clone());
    run.observations.push(result.observation.clone());
    let is_terminal = run.env.done;
    state
        .persist_record(&mut run, is_terminal)
        .await
        .map_err(|error| persistence_error(error).0)?;
    if state.updates.receiver_count() > 0 {
        let _ = state.updates.send((
            id,
            serde_json::json!({"type":"manual_simulation_event","result":result,"snapshot":snap})
                .to_string(),
        ));
    }
    Ok(Json(result))
}
async fn ws(
    Path(id): Path<Uuid>,
    State(state): State<AppState>,
    socket: WebSocketUpgrade,
) -> Result<axum::response::Response, StatusCode> {
    let handle = state.get_run(id).await.ok_or(StatusCode::NOT_FOUND)?;
    let r = handle.lock().await;
    let initial = serde_json::json!({"type":"state","snapshot":r.env.snapshot(),"observation":r.env.observe()}).to_string();
    drop(r);
    Ok(socket.on_upgrade(move |socket| ws_session(socket, id, state.updates.subscribe(), initial)))
}
async fn ws_session(
    mut socket: WebSocket,
    id: Uuid,
    mut updates: broadcast::Receiver<(Uuid, String)>,
    initial: String,
) {
    if socket.send(Message::Text(initial.into())).await.is_err() {
        return;
    }
    loop {
        tokio::select! {
            update = updates.recv() => match update { Ok((run_id, message)) if run_id == id => if socket.send(Message::Text(message.into())).await.is_err() { break }, Ok(_) => {}, Err(_) => break },
            inbound = socket.next() => if inbound.is_none() { break },
        }
    }
}

fn app(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/api/scenarios", get(scenarios))
        .route("/api/scenarios/{id}", get(scenario_by_id))
        .route("/api/worlds/generate", post(generate_world))
        .route("/api/worlds/partition/{seed}", get(world_partition))
        .route("/api/runs", get(runs).post(create))
        .route("/api/runs/{id}", get(snapshot))
        .route("/api/runs/{id}/status", get(run_status))
        .route("/api/runs/{id}/observation", get(observation))
        .route("/api/runs/{id}/step", post(step))
        .route("/api/runs/{id}/manual-step", post(manual_step))
        .route("/api/runs/{id}/pause", post(pause))
        .route("/api/runs/{id}/resume", post(resume))
        .route("/api/runs/{id}/abort", post(abort))
        .route("/api/runs/{id}/provider-error", post(provider_error))
        .route("/api/runs/{id}/stop", post(stop_run))
        .route("/api/runs/{id}/decision", post(record_decision))
        .route("/api/runs/{id}/decision-step", post(decision_step))
        .route("/api/runs/{id}/events", get(events))
        .route("/api/runs/{id}/replay", get(replay))
        .route("/api/replays", get(archived_replays))
        .route("/api/replays/{id}/resume", post(restore_replay))
        .route("/api/benchmarks", get(benchmarks))
        .route("/ws/runs/{id}", get(ws))
        .fallback_service(ServeDir::new("../frontend"))
        .layer(DefaultBodyLimit::max(64 * 1024))
        .layer(
            CorsLayer::new()
                .allow_origin([
                    "http://localhost:3000".parse().unwrap(),
                    "http://127.0.0.1:3000".parse().unwrap(),
                ])
                .allow_methods([Method::GET, Method::POST])
                .allow_headers([CONTENT_TYPE]),
        )
        .with_state(state)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let arguments = std::env::args_os().skip(1).collect::<Vec<_>>();
    if arguments
        .first()
        .is_some_and(|value| value == "--validate-scenario")
    {
        let path = arguments
            .get(1)
            .ok_or_else(|| anyhow::anyhow!("--validate-scenario requires a JSON path"))?;
        if arguments.len() != 2 {
            anyhow::bail!("usage: sim-server --validate-scenario <scenario.json>");
        }
        let raw = std::fs::read(path)?;
        let configured: Scenario = serde_json::from_slice(&raw)?;
        configured.validate()?;
        println!(
            "valid scenario: {} v{} ({}x{}, {} exits, {} routes)",
            configured.id,
            configured.version,
            configured.width,
            configured.height,
            configured.doors.iter().filter(|door| door.is_exit).count(),
            configured.routes.len()
        );
        return Ok(());
    }
    let log_filter = std::env::var("RUST_LOG")
        .or_else(|_| std::env::var("LOG_LEVEL"))
        .unwrap_or_else(|_| "info".into());
    tracing_subscriber::fmt().with_env_filter(log_filter).init();
    let app = app(AppState::default());
    let port = std::env::var("SIM_SERVER_PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(8080);
    let address = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&address).await?;
    tracing::info!(%address, "Rust simulation server listening");
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use sim_core::Direction;
    use tower::ServiceExt;

    #[tokio::test]
    async fn journal_recovers_partial_run_and_compacts_on_completion() {
        let dir = std::env::temp_dir().join(format!("journal-{}", Uuid::new_v4()));
        let state = AppState::with_config(PersistMode::Journal, dir.clone());
        let (_, Json(created)) = create(State(state.clone()), None).await.unwrap();
        let id: Uuid = created["run_id"].as_str().unwrap().parse().unwrap();
        let advance = || {
            decision_step(
                Path(id),
                State(state.clone()),
                Json(
                    serde_json::from_value(serde_json::json!({
                        "action":{"type":"wait"},"decision_summary":"Wait.","provider":"scripted"
                    }))
                    .unwrap(),
                ),
            )
        };
        let _ = advance().await.unwrap();
        let base = dir.join(format!("{id}.replay.json"));
        let initial = std::fs::read(&base).unwrap();
        let _ = advance().await.unwrap();
        let _ = advance().await.unwrap();
        assert_eq!(initial, std::fs::read(&base).unwrap());
        let delta = dir.join(format!("{id}.delta.jsonl"));
        assert_eq!(std::fs::read_to_string(&delta).unwrap().lines().count(), 2);
        let partial = saved_replay_in(&dir, id).unwrap();
        assert_eq!(partial.snapshot.step, 3);
        assert_eq!(partial.decisions.len(), 3);
        assert_eq!(partial.control.simulation_latency_us.len(), 3);
        assert_eq!(partial.timeline.len(), 4);
        assert_eq!(partial.observations.len(), 4);
        let Json(live) = replay(Path(id), State(state.clone())).await.unwrap();
        assert_eq!(
            serde_json::to_vec(&partial.timeline).unwrap(),
            serde_json::to_vec(&live.timeline).unwrap(),
            "archiving must preserve even the least significant bits of metrics"
        );
        assert_eq!(saved_replays_in(&dir)[0].snapshot.step, 3);
        // Simulate a torn final write. Only complete delimited entries may be read.
        use std::io::Write;
        std::fs::OpenOptions::new()
            .append(true)
            .open(&delta)
            .unwrap()
            .write_all(b"{")
            .unwrap();
        let fresh = AppState::with_config(PersistMode::Journal, dir.clone());
        let (_, Json(resumed)) = restore_replay(Path(id), State(fresh)).await.unwrap();
        assert_eq!(resumed["snapshot"]["step"], 3);
        let _ = abort(Path(id), State(state)).await.unwrap();
        assert!(!delta.exists());
        let saved = saved_replay_in(&dir, id).unwrap();
        assert!(saved.snapshot.done);
        assert_eq!(saved.decisions.len(), 3);
        assert_eq!(saved.timeline.len(), 5);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn completed_limit_preserves_live_worlds_and_archived_replays() {
        let dir = std::env::temp_dir().join(format!("retention-{}", Uuid::new_v4()));
        let mut state = AppState::with_config(PersistMode::Terminal, dir.clone());
        state.completed_limit = Some(1);
        let mut ids = Vec::new();
        for _ in 0..3 {
            let (_, Json(row)) = create(State(state.clone()), None).await.unwrap();
            ids.push(row["run_id"].as_str().unwrap().parse::<Uuid>().unwrap());
        }
        for id in &ids[1..] {
            let _ = abort(Path(*id), State(state.clone())).await.unwrap();
        }
        assert!(state.get_run(ids[0]).await.is_some());
        assert!(state.get_run(ids[1]).await.is_none());
        assert!(state.get_run(ids[2]).await.is_some());
        let Json(saved) = replay(Path(ids[1]), State(state)).await.unwrap();
        assert!(saved.snapshot.done);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn persistence_reports_an_unusable_replay_directory() {
        let env = Environment::new(bundled_scenario(), 1).unwrap();
        let path = std::env::temp_dir().join(format!("sim-server-persist-{}", Uuid::new_v4()));
        std::fs::write(&path, "not a directory").unwrap();
        let error = persist_to(
            &path,
            PersistenceInput {
                env: &env,
                world_manifest: None,
                timeline: &[],
                observations: &[],
                decisions: &[],
                actions: &[],
                control: ControlStats::default(),
            },
        )
        .unwrap_err();
        std::fs::remove_file(path).unwrap();
        assert!(error.contains("cannot create replay directory"));
    }

    #[test]
    fn committed_schema_vocabulary_matches_rust_action_boundary() {
        let schema: serde_json::Value =
            serde_json::from_str(include_str!("../../../../schemas/action-request.v1.json"))
                .unwrap();
        let examples = [
            serde_json::json!({"type":"move","direction":"north"}),
            serde_json::json!({"type":"inspect"}),
            serde_json::json!({"type":"pickup"}),
            serde_json::json!({"type":"drop","item_id":"item"}),
            serde_json::json!({"type":"use_item","item_id":"item"}),
            serde_json::json!({"type":"open","target_id":"door"}),
            serde_json::json!({"type":"close","target_id":"door"}),
            serde_json::json!({"type":"talk","target_id":"npc"}),
            serde_json::json!({"type":"give","target_id":"npc","item_id":"item"}),
            serde_json::json!({"type":"wait"}),
            serde_json::json!({"type":"rest"}),
        ];
        let vocabulary = schema["properties"]["type"]["enum"].as_array().unwrap();
        assert_eq!(vocabulary.len(), examples.len());
        for example in examples {
            assert!(vocabulary.contains(&example["type"]));
            assert!(serde_json::from_value::<StrictAction>(example.clone()).is_ok());
            let mut invalid = example;
            invalid["unknown_field"] = serde_json::json!(true);
            assert!(serde_json::from_value::<StrictAction>(invalid).is_err());
        }
        for direction in schema["properties"]["direction"]["anyOf"][0]["enum"]
            .as_array()
            .unwrap()
        {
            assert!(
                serde_json::from_value::<StrictAction>(
                    serde_json::json!({"type":"move","direction":direction})
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn committed_decision_schema_matches_rust_metadata_boundary() {
        let schema: serde_json::Value =
            serde_json::from_str(include_str!("../../../../schemas/agent-decision.v1.json"))
                .unwrap();
        let metadata = &schema["properties"]["agent_metadata"]["anyOf"][0];
        assert_eq!(schema["required"], serde_json::json!(["action"]));
        assert_eq!(metadata["properties"]["confidence"]["maximum"], 1);
        assert_eq!(
            metadata["properties"]["planner"]["properties"]["name"]["maxLength"],
            128
        );
        let accepted = serde_json::json!({
            "action": {"type": "wait"}, "decision_summary": "bounded",
            "provider": "test", "model": null, "latency_ms": 1, "token_usage": null,
            "agent_metadata": {"confidence": 0.5, "value_estimate": -2.0, "policy_entropy": 0.1, "planner": {"name": "astar", "expanded_nodes": 4, "planning_time_ms": 1.5}}
        });
        assert!(serde_json::from_value::<DecisionInput>(accepted).is_ok());
        let rejected = serde_json::json!({
            "action": {"type": "wait"}, "decision_summary": "bounded",
            "provider": "test", "model": null, "latency_ms": 1, "token_usage": null,
            "agent_metadata": {"confidence": 0.5, "reasoning": "not a contract field"}
        });
        assert!(serde_json::from_value::<DecisionInput>(rejected).is_err());
    }

    #[test]
    fn bundled_survival_room_script_escapes() {
        let mut env = Environment::new(scenario(), 42).unwrap();
        let moves = |direction, count| {
            std::iter::repeat_n(Action::Move { direction }, count).collect::<Vec<_>>()
        };
        let mut actions = moves(Direction::East, 3);
        actions.extend(moves(Direction::North, 2));
        actions.push(Action::Open {
            target_id: "key_locker".into(),
        });
        actions.push(Action::Pickup { item_id: None });
        actions.extend(moves(Direction::South, 3));
        actions.extend(moves(Direction::East, 2));
        actions.push(Action::Open {
            target_id: "service_door".into(),
        });
        actions.extend(moves(Direction::East, 3));
        actions.extend(moves(Direction::South, 1));
        actions.extend(moves(Direction::East, 4));
        actions.extend(moves(Direction::North, 2));
        actions.push(Action::Open {
            target_id: "exit_door".into(),
        });
        actions.extend(moves(Direction::East, 1));
        for action in actions {
            env.step(action);
        }
        assert!(env.done);
        assert_eq!(env.terminal_reason.as_deref(), Some("escaped"));
        assert_eq!(env.step, 25);
    }

    #[test]
    fn npc_guided_survival_room_strategy_also_escapes_without_hazard_damage() {
        let mut env = Environment::new(scenario(), 42).unwrap();
        let moves = |direction, count| {
            std::iter::repeat_n(Action::Move { direction }, count).collect::<Vec<_>>()
        };
        let mut actions = moves(Direction::East, 2);
        actions.extend(moves(Direction::South, 1));
        actions.push(Action::Talk {
            target_id: "caretaker".into(),
            message: Some("How do I leave?".into()),
        });
        actions.extend(moves(Direction::East, 1));
        actions.extend(moves(Direction::North, 3));
        actions.push(Action::Open {
            target_id: "key_locker".into(),
        });
        actions.push(Action::Pickup { item_id: None });
        actions.extend(moves(Direction::South, 3));
        actions.extend(moves(Direction::East, 2));
        actions.push(Action::Open {
            target_id: "service_door".into(),
        });
        actions.extend(moves(Direction::East, 3));
        actions.extend(moves(Direction::South, 1));
        actions.extend(moves(Direction::East, 4));
        actions.extend(moves(Direction::North, 2));
        actions.push(Action::Open {
            target_id: "exit_door".into(),
        });
        actions.extend(moves(Direction::East, 1));
        for action in actions {
            env.step(action);
        }
        assert_eq!(env.terminal_reason.as_deref(), Some("escaped"));
        assert_eq!(env.metrics().npc_interactions, 1);
        assert_eq!(env.metrics().hazard_damage_taken, 0);
        assert!(env.events.iter().any(|event| event.kind == "NpcSpoke"));
    }

    #[tokio::test]
    async fn control_clock_accounts_for_wall_time_and_freezes_at_completion() {
        use std::time::Duration;
        let state = AppState::default();
        let (_, Json(created)) = create(State(state.clone()), None).await.unwrap();
        let id: Uuid = created["run_id"].as_str().unwrap().parse().unwrap();
        let handle = state.get_run(id).await.unwrap();
        let mut run = handle.lock().await;
        let start = run.control_since;
        run.transition_control_at(ControlPhase::Paused, start + Duration::from_millis(100));
        run.transition_control_at(ControlPhase::Manual, start + Duration::from_millis(300));
        run.transition_control_at(ControlPhase::Provider, start + Duration::from_millis(600));
        run.transition_control_at(ControlPhase::Finished, start + Duration::from_millis(1000));
        let totals = run.control_snapshot_at(start + Duration::from_secs(60));
        assert_eq!(totals.provider_control_ms, 500);
        assert_eq!(totals.paused_ms, 200);
        assert_eq!(totals.manual_control_ms, 300);
    }

    #[tokio::test]
    async fn manual_runs_count_steps_correctly_and_terminal_controls_are_idempotent() {
        let state = AppState::default();
        let request =
            serde_json::from_value(serde_json::json!({"controller":"manual","max_steps":1}))
                .unwrap();
        let (_, Json(created)) = create(State(state.clone()), Some(Json(request)))
            .await
            .unwrap();
        let id: Uuid = created["run_id"].as_str().unwrap().parse().unwrap();
        let _ = step(
            Path(id),
            State(state.clone()),
            Json(StrictAction(Action::Wait)),
        )
        .await
        .unwrap();
        let before = {
            let handle = state.get_run(id).await.unwrap();
            let run = handle.lock().await;
            let totals = run.control_snapshot();
            assert_eq!(totals.manual_steps, 1);
            assert_eq!(totals.provider_steps, 0);
            assert_eq!(totals.provider_control_ms, 0);
            assert_eq!(totals.simulation_latency_us.len(), 1);
            (run.history.len(), serde_json::to_value(totals).unwrap())
        };
        assert_eq!(
            pause(Path(id), State(state.clone())).await.unwrap_err(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            resume(Path(id), State(state.clone())).await.unwrap_err(),
            StatusCode::CONFLICT
        );
        let _ = abort(Path(id), State(state.clone())).await.unwrap();
        let _ = provider_error(Path(id), State(state.clone()))
            .await
            .unwrap();
        let handle = state.get_run(id).await.unwrap();
        let run = handle.lock().await;
        assert_eq!(run.history.len(), before.0);
        assert_eq!(
            serde_json::to_value(run.control_snapshot()).unwrap(),
            before.1
        );
    }

    #[tokio::test]
    async fn headless_and_terminal_persist_modes_skip_per_step_disk_writes() {
        let headless_dir = std::env::temp_dir().join(format!("sim-headless-{}", Uuid::new_v4()));
        let headless = AppState::with_config(PersistMode::None, headless_dir.clone());
        let request = serde_json::from_value(serde_json::json!({"max_steps":2})).unwrap();
        let (_, Json(created)) = create(State(headless.clone()), Some(Json(request)))
            .await
            .unwrap();
        let id: Uuid = created["run_id"].as_str().unwrap().parse().unwrap();
        let _ = step(
            Path(id),
            State(headless.clone()),
            Json(StrictAction(Action::Wait)),
        )
        .await
        .unwrap();
        let _ = step(
            Path(id),
            State(headless.clone()),
            Json(StrictAction(Action::Wait)),
        )
        .await
        .unwrap();
        assert!(!headless_dir.exists());

        let term_dir = std::env::temp_dir().join(format!("sim-terminal-{}", Uuid::new_v4()));
        let terminal = AppState::with_config(PersistMode::Terminal, term_dir.clone());
        let req2 = serde_json::from_value(serde_json::json!({"max_steps":2})).unwrap();
        let (_, Json(created2)) = create(State(terminal.clone()), Some(Json(req2)))
            .await
            .unwrap();
        let id2: Uuid = created2["run_id"].as_str().unwrap().parse().unwrap();
        let _ = step(
            Path(id2),
            State(terminal.clone()),
            Json(StrictAction(Action::Wait)),
        )
        .await
        .unwrap();
        assert!(!term_dir.join(format!("{id2}.replay.json")).exists());
        let _ = step(
            Path(id2),
            State(terminal.clone()),
            Json(StrictAction(Action::Wait)),
        )
        .await
        .unwrap();
        let saved = saved_replay_in(&term_dir, id2).unwrap();
        assert_eq!(saved.actions.len(), 2);
        assert_eq!(saved.timeline.len(), 3);
        assert_eq!(saved.observations.len(), 3);
        assert!(saved.snapshot.done);
        let log = std::fs::read_to_string(term_dir.join(format!("{id2}.jsonl"))).unwrap();
        let events: Vec<serde_json::Value> = log
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(serde_json::json!(events), serde_json::json!(saved.events));
        let _ = std::fs::remove_dir_all(&term_dir);
    }

    #[tokio::test]
    async fn step_broadcasts_include_current_researcher_snapshot() {
        let state = AppState::default();
        let (_, Json(created)) = create(State(state.clone()), None).await.unwrap();
        let id: Uuid = created["run_id"].as_str().unwrap().parse().unwrap();
        let mut updates = state.updates.subscribe();
        let _ = step(
            Path(id),
            State(state.clone()),
            Json(StrictAction(Action::Wait)),
        )
        .await
        .unwrap();
        let (_, message) = updates.try_recv().unwrap();
        let update: serde_json::Value = serde_json::from_str(&message).unwrap();
        assert_eq!(update["type"], "simulation_event");
        assert_eq!(update["snapshot"]["step"], 1);
        assert_eq!(update["result"]["observation"]["step"], 1);
        assert_eq!(update["snapshot"]["run_id"], created["run_id"]);
        let _ = pause(Path(id), State(state.clone())).await.unwrap();
        updates.try_recv().unwrap();
        let _ = manual_step(Path(id), State(state), Json(StrictAction(Action::Wait)))
            .await
            .unwrap();
        let (_, message) = updates.try_recv().unwrap();
        let update: serde_json::Value = serde_json::from_str(&message).unwrap();
        assert_eq!(update["type"], "manual_simulation_event");
        assert_eq!(update["snapshot"]["step"], 2);
        assert_eq!(update["result"]["observation"]["step"], 2);
    }

    #[tokio::test]
    async fn paused_run_rejects_steps() {
        let app = app(AppState::default());
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let run_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["run_id"]
            .as_str()
            .unwrap()
            .to_owned();

        let replay = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/replay"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(replay.status(), StatusCode::OK);
        let replay_body = axum::body::to_bytes(replay.into_body(), usize::MAX)
            .await
            .unwrap();
        let replay_json = serde_json::from_slice::<serde_json::Value>(&replay_body).unwrap();
        assert_eq!(replay_json["replay_version"], 1);
        assert_eq!(replay_json["seed"], 42);
        assert_eq!(replay_json["scenario_id"], "survival_room");
        assert_eq!(replay_json["scenario_version"], 5);
        assert_eq!(replay_json["observation_mode"], "normal");
        assert_eq!(replay_json["timeline"].as_array().unwrap().len(), 1);
        assert_eq!(replay_json["observations"].as_array().unwrap().len(), 1);

        let pause = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/pause"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pause.status(), StatusCode::OK);

        let status = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/status"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(status.status(), StatusCode::OK);
        let status_body = axum::body::to_bytes(status.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&status_body).unwrap()["paused"],
            true
        );

        let step = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/step"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"type":"wait"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(step.status(), StatusCode::CONFLICT);

        let manual_step = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/manual-step"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"type":"wait"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(manual_step.status(), StatusCode::OK);
        let manual_body = axum::body::to_bytes(manual_step.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&manual_body).unwrap()["step_number"],
            1
        );

        let replay_after_step = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/replay"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let replay_after_step_body =
            axum::body::to_bytes(replay_after_step.into_body(), usize::MAX)
                .await
                .unwrap();
        let replay_after_step_json =
            serde_json::from_slice::<serde_json::Value>(&replay_after_step_body).unwrap();
        assert_eq!(
            replay_after_step_json["timeline"].as_array().unwrap().len(),
            2
        );
        assert_eq!(
            replay_after_step_json["observations"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            replay_after_step_json["actions"].as_array().unwrap().len(),
            1
        );
        assert_eq!(replay_after_step_json["control"]["manual_steps"], 1);
        assert_eq!(replay_after_step_json["control"]["provider_steps"], 0);
        assert!(replay_after_step_json["control"]["paused_ms"].is_u64());

        let still_paused = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/step"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"type":"wait"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(still_paused.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn scenario_lookup_and_benchmark_summary_are_available() {
        let app = app(AppState::default());
        let catalog = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/scenarios")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(catalog.status(), StatusCode::OK);
        let catalog_body = axum::body::to_bytes(catalog.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(
            serde_json::from_slice::<serde_json::Value>(&catalog_body)
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .any(|scenario| scenario["id"] == "survival_room")
        );
        let known = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/scenarios/survival_room")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(known.status(), StatusCode::OK);
        let known_body = axum::body::to_bytes(known.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&known_body).unwrap()["id"],
            "survival_room"
        );

        let missing = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/scenarios/unknown")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let selected = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"scenario_id":"survival_room","seed":7}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(selected.status(), StatusCode::CREATED);

        let unknown_selection = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"scenario_id":"missing"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unknown_selection.status(), StatusCode::BAD_REQUEST);

        let generated_run = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":7,"generated_world":{"seed":99}}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(generated_run.status(), StatusCode::CREATED);
        let generated_run_body = axum::body::to_bytes(generated_run.into_body(), usize::MAX)
            .await
            .unwrap();
        let generated_run_json =
            serde_json::from_slice::<serde_json::Value>(&generated_run_body).unwrap();
        assert_eq!(generated_run_json["world_manifest"]["seed"], 99);
        assert!(
            generated_run_json["world_manifest"]["validation"]["solvable"]
                .as_bool()
                .unwrap()
        );

        let held_out_generated_run = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"seed":7,"generated_world":{"seed":9000,"partition":"test"}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(held_out_generated_run.status(), StatusCode::CREATED);

        let mismatched_partition = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/worlds/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42,"partition":"test"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(mismatched_partition.status(), StatusCode::BAD_REQUEST);

        let generated = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/worlds/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(generated.status(), StatusCode::OK);
        let generated_body = axum::body::to_bytes(generated.into_body(), usize::MAX)
            .await
            .unwrap();
        let generated_json = serde_json::from_slice::<serde_json::Value>(&generated_body).unwrap();
        assert!(generated_json["validation"]["solvable"].as_bool().unwrap());
        assert!(
            generated_json["world_hash"]
                .as_str()
                .unwrap()
                .starts_with("fnv1a64:")
        );

        let held_out = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/worlds/partition/9000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(held_out.status(), StatusCode::OK);
        let held_out_body = axum::body::to_bytes(held_out.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&held_out_body).unwrap(),
            "test"
        );
        let outside_distribution = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/worlds/partition/10000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(outside_distribution.status(), StatusCode::NOT_FOUND);

        let benchmark = app
            .oneshot(
                Request::builder()
                    .uri("/api/benchmarks")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(benchmark.status(), StatusCode::OK);
        let benchmark_body = axum::body::to_bytes(benchmark.into_body(), usize::MAX)
            .await
            .unwrap();
        let benchmark_json = serde_json::from_slice::<serde_json::Value>(&benchmark_body).unwrap();
        assert!(benchmark_json["total_runs"].is_u64());
        assert!(benchmark_json["mean_normalized_score"].is_number());
        assert!(benchmark_json["total_provider_calls"].is_u64());
        assert!(benchmark_json["mean_provider_latency_ms"].is_null());
    }

    #[tokio::test]
    async fn max_step_override_is_validated_by_the_authoritative_server() {
        let app = app(AppState::default());
        let created = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42,"max_steps":1}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::CREATED);
        let body = axum::body::to_bytes(created.into_body(), usize::MAX)
            .await
            .unwrap();
        let run_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["run_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let stepped = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/step"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"type":"wait"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let result = axum::body::to_bytes(stepped.into_body(), usize::MAX)
            .await
            .unwrap();
        let json = serde_json::from_slice::<serde_json::Value>(&result).unwrap();
        assert_eq!(json["terminal_reason"], "timeout");
        assert_eq!(json["step_number"], 1);
        let rejected = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/step"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"type":"wait"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(rejected.status(), StatusCode::CONFLICT);
        let replay_response = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/replay"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let replay_body = axum::body::to_bytes(replay_response.into_body(), usize::MAX)
            .await
            .unwrap();
        let replay_json: serde_json::Value = serde_json::from_slice(&replay_body).unwrap();
        assert_eq!(replay_json["actions"].as_array().unwrap().len(), 1);
        assert_eq!(replay_json["timeline"].as_array().unwrap().len(), 2);
        assert_eq!(replay_json["replay_version"], 1);
    }

    #[tokio::test]
    async fn observation_mode_is_applied_and_recorded_in_replay_metadata() {
        let app = app(AppState::default());
        let created = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42,"observation_mode":"minimal"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(created.into_body(), usize::MAX)
            .await
            .unwrap();
        let created_json = serde_json::from_slice::<serde_json::Value>(&body).unwrap();
        assert_eq!(created_json["observation"]["observation_mode"], "minimal");
        let run_id = created_json["run_id"].as_str().unwrap();
        let replay = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/replay"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let replay_body = axum::body::to_bytes(replay.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&replay_body).unwrap()["observation_mode"],
            "minimal"
        );
    }

    #[tokio::test]
    async fn custom_reward_configuration_is_authoritative_and_replayable() {
        let app = app(AppState::default());
        let created = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"seed":42,"reward_config":{"baseline_per_step":-3,"discovery_bonus":7,"invalid_action_penalty":-4,"terminal_success":50,"terminal_failure":-60}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::CREATED);
        let body = axum::body::to_bytes(created.into_body(), usize::MAX)
            .await
            .unwrap();
        let created_json = serde_json::from_slice::<serde_json::Value>(&body).unwrap();
        assert_eq!(created_json["reward_config"]["baseline_per_step"], -3);
        let run_id = created_json["run_id"].as_str().unwrap();
        let replay = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/replay"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let replay_body = axum::body::to_bytes(replay.into_body(), usize::MAX)
            .await
            .unwrap();
        let replay_json = serde_json::from_slice::<serde_json::Value>(&replay_body).unwrap();
        assert_eq!(replay_json["reward_config"]["terminal_success"], 50);
    }

    #[tokio::test]
    async fn decision_step_validates_before_mutation_and_emits_ordered_updates() {
        let dir = std::env::temp_dir().join(format!("combined-{}", Uuid::new_v4()));
        let state = AppState::with_config(PersistMode::Step, dir.clone());
        let (_, Json(created)) = create(State(state.clone()), None).await.unwrap();
        assert_eq!(created["supports_decision_step"], true);
        let id: Uuid = created["run_id"].as_str().unwrap().parse().unwrap();
        let mut updates = state.updates.subscribe();
        let input = |confidence: f64| {
            Json(
                serde_json::from_value(serde_json::json!({
                    "action":{"type":"wait"}, "provider":"scripted", "decision_summary":"Wait.",
                    "agent_metadata":{"confidence":confidence}
                }))
                .unwrap(),
            )
        };
        assert_eq!(
            decision_step(Path(id), State(state.clone()), input(1.5))
                .await
                .unwrap_err(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        let handle = state.get_run(id).await.unwrap();
        handle.lock().await.paused = true;
        assert_eq!(
            decision_step(Path(id), State(state.clone()), input(0.8))
                .await
                .unwrap_err(),
            StatusCode::CONFLICT
        );
        handle.lock().await.paused = false;
        let Json(result) = decision_step(Path(id), State(state), input(0.8))
            .await
            .unwrap();
        assert_eq!(result.step_number, 1);
        let saved = saved_replay_in(&dir, id).unwrap();
        assert_eq!(saved.decisions.len(), 1);
        assert_eq!(saved.decisions[0].step, 1);
        assert_eq!(saved.actions.len(), 1);
        assert_eq!(
            serde_json::json!(saved.actions[0]),
            serde_json::json!(saved.decisions[0].action)
        );
        for kind in ["agent_decision", "simulation_event"] {
            let (run_id, msg) = updates.try_recv().unwrap();
            assert_eq!(run_id, id);
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&msg).unwrap()["type"],
                kind
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn provider_decisions_are_validated_and_persisted_in_replays() {
        let app = app(AppState::default());
        let created = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(created.into_body(), usize::MAX)
            .await
            .unwrap();
        let run_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["run_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let decision = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/decision"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"action":{"type":"wait"},"decision_summary":"Assess the room.","provider":"scripted","model":null,"latency_ms":0,"token_usage":{"input_tokens":12,"output_tokens":7,"cached_tokens":null,"total_tokens":19},"agent_metadata":{"confidence":0.8,"value_estimate":1.5,"policy_entropy":0.2,"planner":{"name":"astar","expanded_nodes":12,"planning_time_ms":3.5}}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(decision.status(), StatusCode::OK);
        let replay = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/replay"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let replay_body = axum::body::to_bytes(replay.into_body(), usize::MAX)
            .await
            .unwrap();
        let replay_json = serde_json::from_slice::<serde_json::Value>(&replay_body).unwrap();
        assert_eq!(replay_json["decisions"].as_array().unwrap().len(), 1);
        assert_eq!(
            replay_json["decisions"][0]["decision_summary"],
            "Assess the room."
        );
        assert_eq!(
            replay_json["decisions"][0]["token_usage"]["total_tokens"],
            19
        );
        assert_eq!(
            replay_json["decisions"][0]["agent_metadata"]["planner"]["name"],
            "astar"
        );
    }

    #[tokio::test]
    async fn unknown_action_fields_are_rejected_at_the_http_boundary() {
        let app = app(AppState::default());
        let created = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(created.into_body(), usize::MAX)
            .await
            .unwrap();
        let run_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["run_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let invalid = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/step"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"type":"wait","unexpected":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(invalid.status(), StatusCode::UNPROCESSABLE_ENTITY);

        let oversized_target = "x".repeat(129);
        let invalid_length = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/step"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "type": "open",
                            "target_id": oversized_target,
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(invalid_length.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn unknown_generator_config_fields_are_rejected_at_the_http_boundary() {
        let response = app(AppState::default())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/worlds/generate")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"seed":42,"config":{"generator_version":1,"min_width":9,"max_width":11,"min_height":7,"max_height":9,"max_attempts":16,"min_rooms":2,"max_rooms":3,"hazard_kinds":["electrical"],"min_wdith":9}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn provider_error_persists_a_terminal_partial_run() {
        let app = app(AppState::default());
        let created = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":42}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(created.into_body(), usize::MAX)
            .await
            .unwrap();
        let run_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["run_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let terminal = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/provider-error"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let terminal_body = axum::body::to_bytes(terminal.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&terminal_body).unwrap()["terminal_reason"],
            "provider_error"
        );
        let replay = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/runs/{run_id}/replay"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let replay_body = axum::body::to_bytes(replay.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(
            serde_json::from_slice::<serde_json::Value>(&replay_body).unwrap()["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|event| event["type"] == "RunInterrupted")
        );
    }

    #[tokio::test]
    async fn orchestration_budget_stop_reasons_are_strict_and_authoritative() {
        for reason in ["client_timeout", "token_budget_exhausted"] {
            let app = app(AppState::default());
            let created = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/runs")
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"seed":42}"#))
                        .unwrap(),
                )
                .await
                .unwrap();
            let body = axum::body::to_bytes(created.into_body(), usize::MAX)
                .await
                .unwrap();
            let run_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["run_id"]
                .as_str()
                .unwrap()
                .to_owned();
            let stopped = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(format!("/api/runs/{run_id}/stop"))
                        .header("content-type", "application/json")
                        .body(Body::from(format!(r#"{{"reason":"{reason}"}}"#)))
                        .unwrap(),
                )
                .await
                .unwrap();
            let stopped_body = axum::body::to_bytes(stopped.into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&stopped_body).unwrap()["terminal_reason"],
                reason
            );
        }
    }

    #[tokio::test]
    async fn generated_world_replay_can_reconstruct_without_catalog_state() {
        let app = app(AppState::default());
        let created = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"seed":987,"generated_world":{"seed":654}}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(created.into_body(), usize::MAX)
            .await
            .unwrap();
        let created_json = serde_json::from_slice::<serde_json::Value>(&body).unwrap();
        assert_eq!(created_json["world_manifest"]["seed"], 654);
        let run_id = created_json["run_id"].as_str().unwrap().to_owned();
        app.clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/runs/{run_id}/step"))
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"type":"wait"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        let restored = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/replays/{run_id}/resume"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let restored_status = restored.status();
        let restored_body = axum::body::to_bytes(restored.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            restored_status,
            StatusCode::CREATED,
            "{}",
            String::from_utf8_lossy(&restored_body)
        );
        let restored_json = serde_json::from_slice::<serde_json::Value>(&restored_body).unwrap();
        assert_eq!(restored_json["restored_from"], run_id);
        assert_eq!(restored_json["snapshot"]["step"], 1);
        assert_ne!(restored_json["run_id"], run_id);
        assert_eq!(restored_json["seed"], 987);
        assert_eq!(
            restored_json["scenario_id"],
            created_json["world_manifest"]["scenario"]["id"]
        );
        assert_eq!(
            restored_json["world_manifest"],
            created_json["world_manifest"]
        );
        assert_eq!(
            restored_json["reward_config"],
            created_json["reward_config"]
        );
    }
}
