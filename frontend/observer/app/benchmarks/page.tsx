"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

type Snapshot = {
  run_id: string; step: number; done: boolean; terminal_reason?: string;
  agent: { health: number };
  metrics: { invalid_actions: number; normalized_score: number; hazard_damage_taken?: number };
};
type Replay = { snapshot: Snapshot };
type BenchmarkSummary = {
  total_runs: number; completed_runs: number; escaped_runs: number; success_rate: number;
  mean_steps: number; mean_simulated_time: number; mean_normalized_score: number;
  mean_final_health: number; mean_invalid_actions: number; mean_hazard_damage: number;
  total_provider_calls: number; mean_provider_latency_ms: number | null;
  total_input_tokens: number | null; total_output_tokens: number | null;
};
type MetricDist = { mean: number; std: number; iqm: number; iqr: number; ci95_low: number; ci95_high: number };
type LearningCurvePoint = {
  episodes_completed: number;
  mean_episode_return: MetricDist;
  success_rate: MetricDist;
};
type StudyReport = {
  experiment_name: string;
  algorithm: string;
  observation_mode: string;
  aggregates: Record<string, MetricDist>;
  learning_curve?: LearningCurvePoint[];
};

type CurveMetric = "mean_episode_return" | "success_rate";

export function buildRunsCsv(runs: Snapshot[]): string {
  const header = "run_id,step,done,terminal_reason,health,normalized_score,invalid_actions,hazard_damage";
  const rows = runs.map((run) => [
    run.run_id,
    run.step,
    run.done,
    run.terminal_reason ?? "",
    run.agent.health,
    run.metrics.normalized_score.toFixed(2),
    run.metrics.invalid_actions,
    run.metrics.hazard_damage_taken ?? 0,
  ].join(","));
  return [header, ...rows].join("\n") + "\n";
}

function StudyLearningCurveSvg({ study, metric }: { study: StudyReport; metric: CurveMetric }) {
  const curve = study.learning_curve ?? [];
  if (curve.length === 0) return null;
  const width = 360;
  const height = 120;
  const padL = 44;
  const padR = 14;
  const padT = 16;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const xs = curve.map((pt) => pt.episodes_completed);
  const series = curve.map((pt) => pt[metric]);
  const lows = series.map((d) => d.ci95_low);
  const highs = series.map((d) => d.ci95_high);
  const means = series.map((d) => d.mean);
  const iqms = series.map((d) => d.iqm);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...lows, ...means, ...iqms);
  const maxY = Math.max(...highs, ...means, ...iqms);
  const spanX = Math.max(maxX - minX, 1);
  const spanY = Math.max(maxY - minY, 1e-3);
  const px = (x: number) => (curve.length === 1 ? padL + plotW / 2 : padL + ((x - minX) / spanX) * plotW);
  const py = (y: number) => padT + plotH - ((y - minY) / spanY) * plotH;
  const meanPts = curve.map((pt, idx) => `${px(pt.episodes_completed).toFixed(1)},${py(means[idx]).toFixed(1)}`).join(" ");
  const iqmPts = curve.map((pt, idx) => `${px(pt.episodes_completed).toFixed(1)},${py(iqms[idx]).toFixed(1)}`).join(" ");
  const upper = curve.map((pt, idx) => `${px(pt.episodes_completed).toFixed(1)},${py(highs[idx]).toFixed(1)}`);
  const lower = [...curve].reverse().map((pt, revIdx) => `${px(pt.episodes_completed).toFixed(1)},${py(lows[curve.length - 1 - revIdx]).toFixed(1)}`);
  const bandPts = [...upper, ...lower].join(" ");
  const fmtY = (val: number) => (metric === "success_rate" ? `${(val * 100).toFixed(0)}%` : val.toFixed(1));

  return (
    <svg
      role="img"
      aria-label={`Learning curve for ${study.experiment_name}`}
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: "100%", maxWidth: 420, height: 120, marginTop: "0.5rem", background: "#0f172a", borderRadius: 6 }}
    >
      <rect x={padL} y={padT} width={plotW} height={plotH} fill="#1e293b" stroke="#334155" />
      {curve.length > 1 && <polygon points={bandPts} fill="#38bdf8" fillOpacity={0.22} />}
      {curve.length > 1 ? (
        <>
          <polyline points={meanPts} fill="none" stroke="#38bdf8" strokeWidth={2} />
          <polyline points={iqmPts} fill="none" stroke="#a855f7" strokeWidth={1.75} strokeDasharray="4,3" />
        </>
      ) : (
        <circle cx={px(xs[0])} cy={py(means[0])} r={4} fill="#38bdf8" />
      )}
      <text x={padL - 5} y={padT + 9} textAnchor="end" fill="#94a3b8" fontFamily="monospace" fontSize={9}>{fmtY(maxY)}</text>
      <text x={padL - 5} y={padT + plotH} textAnchor="end" fill="#94a3b8" fontFamily="monospace" fontSize={9}>{fmtY(minY)}</text>
      <text x={padL} y={height - 6} fill="#94a3b8" fontFamily="monospace" fontSize={9}>ep {minX}</text>
      <text x={width - padR} y={height - 6} textAnchor="end" fill="#94a3b8" fontFamily="monospace" fontSize={9}>ep {maxX}</text>
    </svg>
  );
}

const OVERLAY_PALETTE = ["#38bdf8", "#a855f7", "#22c55e", "#f97316", "#f43f5e"];

function MultiStudyOverlaySvg({ studies, metric }: { studies: Array<{ path: string; data: StudyReport }>; metric: CurveMetric }) {
  const valid = studies.filter((s) => (s.data.learning_curve?.length ?? 0) > 1);
  if (valid.length < 2) return null;
  const width = 420;
  const height = 135;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const allPts = valid.flatMap((s) => s.data.learning_curve ?? []);
  const minX = Math.min(...allPts.map((p) => p.episodes_completed));
  const maxX = Math.max(...allPts.map((p) => p.episodes_completed));
  const minY = Math.min(...allPts.map((p) => p[metric].mean));
  const maxY = Math.max(...allPts.map((p) => p[metric].mean));
  const spanX = Math.max(maxX - minX, 1);
  const spanY = Math.max(maxY - minY, 1e-3);
  const px = (x: number) => padL + ((x - minX) / spanX) * plotW;
  const py = (y: number) => padT + plotH - ((y - minY) / spanY) * plotH;
  const fmtY = (val: number) => (metric === "success_rate" ? `${(val * 100).toFixed(0)}%` : val.toFixed(1));

  return (
    <div style={{ marginTop: "0.75rem" }}>
      <svg
        role="img"
        aria-label="Multi-study overlay comparison"
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", maxWidth: 460, height: 135, background: "#0f172a", borderRadius: 6 }}
      >
        <rect x={padL} y={padT} width={plotW} height={plotH} fill="#1e293b" stroke="#334155" />
        {valid.map((entry, idx) => {
          const pts = (entry.data.learning_curve ?? [])
            .map((pt) => `${px(pt.episodes_completed).toFixed(1)},${py(pt[metric].mean).toFixed(1)}`)
            .join(" ");
          return (
            <polyline
              key={entry.path}
              points={pts}
              fill="none"
              stroke={OVERLAY_PALETTE[idx % OVERLAY_PALETTE.length]}
              strokeWidth={2.2}
            />
          );
        })}
        <text x={padL - 5} y={padT + 9} textAnchor="end" fill="#94a3b8" fontFamily="monospace" fontSize={9}>{fmtY(maxY)}</text>
        <text x={padL - 5} y={padT + plotH} textAnchor="end" fill="#94a3b8" fontFamily="monospace" fontSize={9}>{fmtY(minY)}</text>
        <text x={padL} y={height - 6} fill="#94a3b8" fontFamily="monospace" fontSize={9}>ep {minX}</text>
        <text x={width - padR} y={height - 6} textAnchor="end" fill="#94a3b8" fontFamily="monospace" fontSize={9}>ep {maxX}</text>
      </svg>
      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", fontSize: 11, marginTop: 4 }}>
        {valid.map((entry, idx) => (
          <span key={entry.path} style={{ color: OVERLAY_PALETTE[idx % OVERLAY_PALETTE.length] }}>
            ● {entry.data.algorithm} ({entry.data.experiment_name})
          </span>
        ))}
      </div>
    </div>
  );
}
type OODMatrix = {
  policy: string;
  conditions: Array<{
    name: string;
    axis: string;
    observation_mode: string;
    success_rate: number;
    delta_success_rate: number;
    mean_episode_return: number;
    delta_mean_return: number;
    invalid_action_rate: number;
  }>;
};
type ReportsPayload = {
  studies: Array<{ path: string; data: StudyReport }>;
  ood_matrices: Array<{ path: string; data: OODMatrix }>;
};

const API = process.env.NEXT_PUBLIC_SIM_SERVER_URL ?? "http://localhost:8080";

export default function BenchmarksPage() {
  const [runs, setRuns] = useState<Snapshot[]>([]);
  const [summary, setSummary] = useState<BenchmarkSummary>();
  const [reports, setReports] = useState<ReportsPayload>({ studies: [], ood_matrices: [] });
  const [error, setError] = useState<string>();
  const [leftId, setLeftId] = useState("");
  const [rightId, setRightId] = useState("");
  const [curveMetric, setCurveMetric] = useState<CurveMetric>("mean_episode_return");

  function downloadCsv() {
    const csv = buildRunsCsv(runs);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "embodied-benchmarks.csv";
    link.click();
    URL.revokeObjectURL(url);
  }

  async function load() {
    try {
      const [current, archived, aggregate] = await Promise.all([
        fetch(API + "/api/runs"),
        fetch(API + "/api/replays"),
        fetch(API + "/api/benchmarks"),
      ]);
      if (!current.ok || !archived.ok || !aggregate.ok) throw new Error("Simulation server is unavailable.");
      const snapshots = (await current.json()) as Snapshot[];
      const replays = (await archived.json()) as Replay[];
      const unique = new Map(snapshots.map((snapshot) => [snapshot.run_id, snapshot]));
      replays.forEach((replay) => unique.set(replay.snapshot.run_id, replay.snapshot));
      const loaded = [...unique.values()];
      setRuns(loaded);
      setLeftId((currentId) => currentId || loaded[0]?.run_id || "");
      setRightId((currentId) => currentId || loaded[1]?.run_id || loaded[0]?.run_id || "");
      setSummary((await aggregate.json()) as BenchmarkSummary);
      setError(undefined);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to load benchmarks.");
    }
    try {
      const repRes = await fetch("/api/reports");
      if (repRes.ok) {
        const data = (await repRes.json()) as Partial<ReportsPayload>;
        setReports({
          studies: Array.isArray(data.studies) ? data.studies : [],
          ood_matrices: Array.isArray(data.ood_matrices) ? data.ood_matrices : [],
        });
      }
    } catch {
      // optional local report scan
    }
  }
  useEffect(() => { const timer = window.setTimeout(() => { void load(); }, 0); return () => window.clearTimeout(timer); }, []);

  const completed = runs.filter((run) => run.done);
  const left = runs.find((run) => run.run_id === leftId);
  const right = runs.find((run) => run.run_id === rightId);
  const delta = (rightValue?: number, leftValue?: number) => rightValue === undefined || leftValue === undefined ? "—" : (rightValue - leftValue).toFixed(1);

  return <main className="benchmark-page">
    <header><div><p>RESEARCH BENCHMARKS / V2.3</p><h1>Run comparison</h1></div><nav className="nav-links" aria-label="Primary"><Link href="/">Observer</Link><Link href="/compare">Replay diff</Link><Link href="/worlds">World studio</Link></nav></header>
    <section>
      <div className="panel"><span>AUTHORITATIVE AGGREGATE</span><div className="metrics">
        <b>RUNS {summary?.total_runs ?? 0}</b><b>COMPLETED {summary?.completed_runs ?? 0}</b><b>SUCCESS {summary ? (summary.success_rate * 100).toFixed(0) : 0}%</b><b>MEAN STEPS {summary?.mean_steps.toFixed(1) ?? "0.0"}</b><b>MEAN SCORE {summary?.mean_normalized_score.toFixed(1) ?? "0.0"}</b><b>MEAN HEALTH {summary?.mean_final_health.toFixed(1) ?? "0.0"}</b><b>INVALID {summary?.mean_invalid_actions.toFixed(1) ?? "0.0"}</b><b>HAZARD {summary?.mean_hazard_damage.toFixed(1) ?? "0.0"}</b><b>PROVIDER CALLS {summary?.total_provider_calls ?? 0}</b><b>MEAN LATENCY {summary?.mean_provider_latency_ms == null ? "unavailable" : summary.mean_provider_latency_ms.toFixed(1) + " ms"}</b><b>INPUT TOKENS {summary?.total_input_tokens ?? "unavailable"}</b><b>OUTPUT TOKENS {summary?.total_output_tokens ?? "unavailable"}</b>
      </div><button onClick={() => void load()}>Refresh</button><button type="button" onClick={downloadCsv} disabled={runs.length === 0}>Export CSV</button></div>
      <div className="panel"><span>PAIRWISE DELTA (RIGHT − LEFT)</span><div className="compare-controls">
        <label>Left run<select aria-label="Left run" value={leftId} onChange={(event) => setLeftId(event.target.value)}>{completed.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id.slice(0, 8)} · {run.terminal_reason}</option>)}</select></label>
        <label>Right run<select aria-label="Right run" value={rightId} onChange={(event) => setRightId(event.target.value)}>{completed.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id.slice(0, 8)} · {run.terminal_reason}</option>)}</select></label>
      </div><div className="metrics"><b>SCORE Δ {delta(right?.metrics.normalized_score, left?.metrics.normalized_score)}</b><b>STEPS Δ {delta(right?.step, left?.step)}</b><b>HEALTH Δ {delta(right?.agent.health, left?.agent.health)}</b><b>INVALID Δ {delta(right?.metrics.invalid_actions, left?.metrics.invalid_actions)}</b><b>HAZARD Δ {delta(right?.metrics.hazard_damage_taken, left?.metrics.hazard_damage_taken)}</b></div></div>
      {reports.studies.length > 0 && (
        <div className="panel">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span>MULTI-SEED RL STUDIES (IQM &amp; 95% CI)</span>
            <label style={{ fontSize: 12 }}>
              Curve metric{" "}
              <select aria-label="Curve metric" value={curveMetric} onChange={(e) => setCurveMetric(e.target.value as CurveMetric)}>
                <option value="mean_episode_return">Mean return</option>
                <option value="success_rate">Success rate</option>
              </select>
            </label>
          </div>
          <MultiStudyOverlaySvg studies={reports.studies} metric={curveMetric} />
          {reports.studies.map((entry) => (
            <div key={entry.path} style={{ marginTop: "0.5rem" }}>
              <strong>{entry.data.algorithm} · {entry.data.experiment_name} ({entry.data.observation_mode})</strong>
              <div className="metrics">
                {entry.data.aggregates.mean_episode_return && (
                  <b>RETURN IQM {entry.data.aggregates.mean_episode_return.iqm.toFixed(2)} [{entry.data.aggregates.mean_episode_return.ci95_low.toFixed(1)}, {entry.data.aggregates.mean_episode_return.ci95_high.toFixed(1)}]</b>
                )}
                {entry.data.aggregates.success_rate && (
                  <b>SUCCESS IQM {(entry.data.aggregates.success_rate.iqm * 100).toFixed(1)}%</b>
                )}
                {entry.data.aggregates.inference_hz && (
                  <b>HZ {entry.data.aggregates.inference_hz.mean.toFixed(0)}</b>
                )}
              </div>
              <StudyLearningCurveSvg study={entry.data} metric={curveMetric} />
            </div>
          ))}
        </div>
      )}
      {reports.ood_matrices.length > 0 && (
        <div className="panel">
          <span>OOD SHIFT MATRICES</span>
          {reports.ood_matrices.map((entry) => (
            <div key={entry.path} style={{ marginTop: "0.5rem" }}>
              <strong>{entry.data.policy}</strong>
              <div className="metrics">
                {entry.data.conditions.map((cond) => (
                  <b key={cond.name}>
                    {cond.name}: {cond.mean_episode_return.toFixed(1)} ({cond.delta_mean_return >= 0 ? "+" : ""}{cond.delta_mean_return.toFixed(1)})
                  </b>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
      <div className="panel"><span>COMPLETED RUNS</span><ol>{completed.map((run) => <li key={run.run_id}><Link href={'/replay/' + run.run_id}>{run.terminal_reason ?? "completed"}</Link> · {run.step} steps · score {run.metrics.normalized_score.toFixed(1)}</li>)}</ol>{!completed.length && <p className="empty">No completed local runs yet.</p>}</div>
      {error && <p className="error">{error}</p>}
    </section>
  </main>;
}
