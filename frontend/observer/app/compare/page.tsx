"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

type Pos = { x: number; y: number };
type Door = { id?: string; position: Pos; open?: boolean; is_exit?: boolean };
type Item = { id?: string; position: Pos };
type Hazard = { id?: string; position: Pos; active?: boolean };
type Frame = {
  run_id: string;
  step: number;
  width: number;
  height: number;
  done: boolean;
  terminal_reason?: string | null;
  walls?: Pos[];
  doors?: Door[];
  items?: Item[];
  hazards?: Hazard[];
  agent: { position: Pos; health: number; energy: number; hydration: number };
  metrics: { normalized_score: number; invalid_actions: number };
};
type Replay = {
  seed: number;
  scenario_id: string;
  observation_mode?: string;
  snapshot: Frame;
  timeline: Frame[];
};

const API = process.env.NEXT_PUBLIC_SIM_SERVER_URL ?? "http://localhost:8080";

export function findFirstDivergenceStep(left: Frame[], right: Frame[]): number | null {
  const len = Math.min(left.length, right.length);
  for (let i = 0; i < len; i += 1) {
    const lp = left[i].agent.position;
    const rp = right[i].agent.position;
    if (lp.x !== rp.x || lp.y !== rp.y || left[i].agent.health !== right[i].agent.health) {
      return i;
    }
  }
  return left.length !== right.length ? len : null;
}

function ReplayGridCanvas({
  timeline,
  stepIndex,
  diverged,
}: {
  timeline: Frame[];
  stepIndex: number;
  diverged: boolean;
}) {
  const clamped = Math.min(stepIndex, Math.max(timeline.length - 1, 0));
  const frame = timeline[clamped];
  if (!frame) return null;
  const cell = 24;
  const w = Math.max(frame.width || 8, 1);
  const h = Math.max(frame.height || 6, 1);
  const wallSet = new Set((frame.walls ?? []).map((p) => `${p.x},${p.y}`));
  const trail = timeline
    .slice(0, clamped + 1)
    .map((f) => `${f.agent.position.x * cell + cell / 2},${f.agent.position.y * cell + cell / 2}`)
    .join(" ");

  return (
    <svg
      role="img"
      aria-label={`Grid for ${frame.run_id} step ${frame.step}`}
      viewBox={`0 0 ${w * cell} ${h * cell}`}
      style={{ width: "100%", maxHeight: 240, background: "#0f172a", borderRadius: 8, marginTop: "0.5rem" }}
    >
      {Array.from({ length: h }, (_, y) =>
        Array.from({ length: w }, (__, x) => (
          <rect
            key={`${x}-${y}`}
            x={x * cell + 1}
            y={y * cell + 1}
            width={cell - 2}
            height={cell - 2}
            rx={2}
            fill={wallSet.has(`${x},${y}`) ? "#334155" : "#1e293b"}
          />
        )),
      )}
      {(frame.doors ?? []).map((door, idx) => (
        <rect
          key={`d-${idx}`}
          x={door.position.x * cell + 3}
          y={door.position.y * cell + 3}
          width={cell - 6}
          height={cell - 6}
          rx={3}
          fill={door.open ? "#22c55e" : door.is_exit ? "#eab308" : "#f97316"}
        />
      ))}
      {(frame.items ?? []).map((item, idx) => (
        <circle
          key={`i-${idx}`}
          cx={item.position.x * cell + cell / 2}
          cy={item.position.y * cell + cell / 2}
          r={cell / 5}
          fill="#38bdf8"
        />
      ))}
      {(frame.hazards ?? []).map((haz, idx) => (
        <circle
          key={`h-${idx}`}
          cx={haz.position.x * cell + cell / 2}
          cy={haz.position.y * cell + cell / 2}
          r={cell / 3.5}
          fill={haz.active === false ? "#64748b" : "#ef4444"}
          fillOpacity={0.75}
        />
      ))}
      {clamped > 0 && (
        <polyline
          points={trail}
          fill="none"
          stroke="#a855f7"
          strokeWidth={2.5}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}
      <circle
        cx={frame.agent.position.x * cell + cell / 2}
        cy={frame.agent.position.y * cell + cell / 2}
        r={cell / 3}
        fill={diverged ? "#f43f5e" : "#22d3ee"}
        stroke="#ffffff"
        strokeWidth={2}
      />
    </svg>
  );
}

export default function CompareReplaysPage() {
  const [replays, setReplays] = useState<Replay[]>([]);
  const [leftId, setLeftId] = useState("");
  const [rightId, setRightId] = useState("");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(400);
  const [error, setError] = useState<string>();

  useEffect(() => {
    let active = true;
    fetch(`${API}/api/replays`)
      .then((res) => {
        if (!res.ok) throw new Error("Unable to load replays from simulation server.");
        return res.json() as Promise<Replay[]>;
      })
      .then((loaded) => {
        if (!active) return;
        setReplays(loaded);
        if (loaded.length > 0) {
          setLeftId(loaded[0].snapshot.run_id);
          setRightId(loaded[1]?.snapshot.run_id ?? loaded[0].snapshot.run_id);
        }
      })
      .catch((reason) => {
        if (active) setError(reason instanceof Error ? reason.message : "Failed to load replays.");
      });
    return () => {
      active = false;
    };
  }, []);

  const left = replays.find((r) => r.snapshot.run_id === leftId);
  const right = replays.find((r) => r.snapshot.run_id === rightId);
  const maxStep = Math.max((left?.timeline.length ?? 1) - 1, (right?.timeline.length ?? 1) - 1, 0);
  const clampedStep = Math.min(step, maxStep);
  const leftFrame = left?.timeline[Math.min(clampedStep, left.timeline.length - 1)];
  const rightFrame = right?.timeline[Math.min(clampedStep, right.timeline.length - 1)];

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setStep((cur) => {
        if (cur >= maxStep) {
          setPlaying(false);
          return maxStep;
        }
        return cur + 1;
      });
    }, speedMs);
    return () => window.clearInterval(timer);
  }, [playing, speedMs, maxStep]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "SELECT" || target.tagName === "TEXTAREA" || target.isContentEditable)) {
        return;
      }
      if (event.key === " " || event.code === "Space") {
        event.preventDefault();
        setPlaying((p) => !p);
      } else if (event.key === "ArrowLeft") {
        event.preventDefault();
        setPlaying(false);
        setStep((s) => Math.max(0, s - 1));
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        setPlaying(false);
        setStep((s) => Math.min(maxStep, s + 1));
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [maxStep]);

  const divergenceStep =
    left && right ? findFirstDivergenceStep(left.timeline, right.timeline) : null;
  const isDivergedHere =
    leftFrame !== undefined &&
    rightFrame !== undefined &&
    (leftFrame.agent.position.x !== rightFrame.agent.position.x ||
      leftFrame.agent.position.y !== rightFrame.agent.position.y);

  return (
    <main className="benchmark-page">
      <header>
        <div>
          <p>RESEARCH DIAGNOSTICS / V2.3</p>
          <h1>Side-by-side replay diff</h1>
        </div>
        <nav className="nav-links" aria-label="Primary">
          <Link href="/">Observer</Link>
          <Link href="/benchmarks">Benchmarks</Link>
          <Link href="/worlds">World studio</Link>
        </nav>
      </header>

      <section>
        <div className="panel">
          <span>REPLAY SELECTION &amp; SYNCHRONIZED PLAYBACK</span>
          <div className="compare-controls">
            <label>
              Left replay
              <select aria-label="Left replay" value={leftId} onChange={(e) => { setLeftId(e.target.value); setStep(0); setPlaying(false); }}>
                {replays.map((r) => (
                  <option key={r.snapshot.run_id} value={r.snapshot.run_id}>
                    {r.snapshot.run_id.slice(0, 8)} · seed {r.seed} · {r.snapshot.terminal_reason ?? "active"}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Right replay
              <select aria-label="Right replay" value={rightId} onChange={(e) => { setRightId(e.target.value); setStep(0); setPlaying(false); }}>
                {replays.map((r) => (
                  <option key={r.snapshot.run_id} value={r.snapshot.run_id}>
                    {r.snapshot.run_id.slice(0, 8)} · seed {r.seed} · {r.snapshot.terminal_reason ?? "active"}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div style={{ marginTop: "0.75rem", display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.75rem" }}>
            <button type="button" onClick={() => setPlaying((p) => !p)}>
              {playing ? "Pause" : "Play"}
            </button>
            <button type="button" onClick={() => setStep((s) => Math.max(0, s - 1))}>
              Prev
            </button>
            <button type="button" onClick={() => setStep((s) => Math.min(maxStep, s + 1))}>
              Next
            </button>
            <select aria-label="Playback speed" value={speedMs} onChange={(e) => setSpeedMs(Number(e.target.value))}>
              <option value={800}>0.5x</option>
              <option value={400}>1x</option>
              <option value={200}>2x</option>
              <option value={100}>4x</option>
            </select>
            <small style={{ opacity: 0.75 }}>Shortcuts: Space play/pause · ←/→ step</small>
            <label style={{ flex: 1, minWidth: 160 }}>
              Step {clampedStep} / {maxStep}
              <input
                aria-label="Synchronized step"
                type="range"
                min={0}
                max={maxStep}
                value={clampedStep}
                onChange={(e) => setStep(Number(e.target.value))}
                style={{ width: "100%" }}
              />
            </label>
            {divergenceStep !== null ? (
              <button type="button" onClick={() => setStep(divergenceStep)}>
                Jump to divergence (step {divergenceStep})
              </button>
            ) : (
              <span>No trajectory divergence detected</span>
            )}
          </div>
        </div>

        {left && right && leftFrame && rightFrame && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem" }}>
            {[
              { label: "LEFT RUN", replay: left, frame: leftFrame },
              { label: "RIGHT RUN", replay: right, frame: rightFrame },
            ].map(({ label, replay, frame }) => (
              <div key={label} className="panel">
                <span>
                  {label} · {frame.run_id.slice(0, 8)} {isDivergedHere ? "· DIVERGED" : ""}
                </span>
                <div className="metrics">
                  <b>POS ({frame.agent.position.x}, {frame.agent.position.y})</b>
                  <b>HP {frame.agent.health}</b>
                  <b>EN {frame.agent.energy}</b>
                  <b>HY {frame.agent.hydration}</b>
                  <b>SCORE {frame.metrics.normalized_score.toFixed(1)}</b>
                  <b>INVALID {frame.metrics.invalid_actions}</b>
                </div>
                <ReplayGridCanvas timeline={replay.timeline} stepIndex={clampedStep} diverged={isDivergedHere} />
              </div>
            ))}
          </div>
        )}
        {error && <p className="error">{error}</p>}
      </section>
    </main>
  );
}
