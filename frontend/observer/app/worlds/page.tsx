"use client";

import Link from "next/link";
import { useState } from "react";

type Pos = { x: number; y: number };
type Door = { id: string; position: Pos; locked: boolean; open: boolean; key_id?: string | null; is_exit: boolean };
type Item = { id: string; name: string; kind: string; position: Pos };
type Hazard = { id: string; position: Pos; kind: string; active: boolean };
type Npc = { id: string; position: Pos; inventory?: string[] };
type Room = { id: string; name: string; min: Pos; max: Pos };

type GeneratedManifest = {
  manifest_version: number;
  generator_version: number;
  seed: number;
  world_hash: string;
  dimensions: Pos;
  generation_attempt: number;
  validation: {
    geometry_valid: boolean;
    spawn_valid: boolean;
    required_key_reachable: boolean;
    exit_reachable: boolean;
    solvable: boolean;
    optimal_steps?: number | null;
  };
  scenario: {
    id: string;
    name: string;
    width: number;
    height: number;
    spawn: Pos;
    goal: string;
    walls: Pos[];
    items: Item[];
    doors: Door[];
    hazards: Hazard[];
    npc?: Npc | null;
    rooms?: Room[];
  };
};

const API = process.env.NEXT_PUBLIC_SIM_SERVER_URL ?? "http://localhost:8080";
const ALL_HAZARDS = ["electrical", "fire", "toxic_gas"] as const;

export default function WorldStudioPage() {
  const [seed, setSeed] = useState(42);
  const [minRooms, setMinRooms] = useState(3);
  const [maxRooms, setMaxRooms] = useState(4);
  const [minWidth, setMinWidth] = useState(11);
  const [maxWidth, setMaxWidth] = useState(15);
  const [minHeight, setMinHeight] = useState(7);
  const [maxHeight, setMaxHeight] = useState(9);
  const [multiKeyChain, setMultiKeyChain] = useState(true);
  const [hazards, setHazards] = useState<string[]>(["electrical", "fire"]);
  const [manifest, setManifest] = useState<GeneratedManifest | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>();

  const configPayload = {
    generator_version: 1,
    min_width: minWidth,
    max_width: maxWidth,
    min_height: minHeight,
    max_height: maxHeight,
    max_attempts: 16,
    min_rooms: minRooms,
    max_rooms: maxRooms,
    hazard_kinds: hazards.length > 0 ? hazards : ["electrical"],
    multi_key_chain: multiKeyChain,
  };

  function toggleHazard(kind: string) {
    setHazards((current) => {
      if (current.includes(kind)) {
        const next = current.filter((h) => h !== kind);
        return next.length > 0 ? next : current;
      }
      return [...current, kind];
    });
  }

  async function generateWorld() {
    setLoading(true);
    setError(undefined);
    try {
      const response = await fetch(`${API}/api/worlds/generate`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ seed, config: configPayload }),
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(detail || "World generation failed.");
      }
      const data = (await response.json()) as GeneratedManifest;
      setManifest(data);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Unable to reach Rust simulation server.");
    } finally {
      setLoading(false);
    }
  }

  const scenario = manifest?.scenario;
  const cell = 28;
  const wallSet = new Set((scenario?.walls ?? []).map((p) => `${p.x},${p.y}`));
  const npcInventory = new Set(scenario?.npc?.inventory ?? []);

  return (
    <main className="benchmark-page">
      <header>
        <div>
          <p>WORLD GENERATOR STUDIO / V2.3</p>
          <h1>Procedural world preview</h1>
        </div>
        <nav className="nav-links" aria-label="Primary">
          <Link href="/">Observer</Link>
          <Link href="/benchmarks">Benchmarks</Link>
          <Link href="/compare">Replay diff</Link>
        </nav>
      </header>

      <section>
        <div className="panel">
          <span>GENERATED MAP PREVIEW</span>
          {scenario ? (
            <>
              <p style={{ marginTop: 8 }}>{scenario.goal}</p>
              <svg
                role="img"
                aria-label={`Generated world map seed ${manifest.seed}`}
                viewBox={`0 0 ${scenario.width * cell} ${scenario.height * cell}`}
                style={{ width: "100%", maxHeight: 360, background: "#0f172a", borderRadius: 8, marginTop: 8 }}
              >
                {Array.from({ length: scenario.height }, (_, y) =>
                  Array.from({ length: scenario.width }, (__, x) => (
                    <rect
                      key={`${x}-${y}`}
                      x={x * cell + 1}
                      y={y * cell + 1}
                      width={cell - 2}
                      height={cell - 2}
                      rx={3}
                      fill={wallSet.has(`${x},${y}`) ? "#334155" : "#1e293b"}
                    />
                  )),
                )}
                {scenario.doors.map((door) => (
                  <rect
                    key={door.id}
                    x={door.position.x * cell + 3}
                    y={door.position.y * cell + 3}
                    width={cell - 6}
                    height={cell - 6}
                    rx={4}
                    fill={door.is_exit ? "#eab308" : door.locked ? "#f97316" : "#22c55e"}
                  >
                    <title>{`${door.id} (${door.locked ? "locked" : "open"})`}</title>
                  </rect>
                ))}
                {scenario.hazards.map((haz) => (
                  <circle
                    key={haz.id}
                    cx={haz.position.x * cell + cell / 2}
                    cy={haz.position.y * cell + cell / 2}
                    r={cell / 3.2}
                    fill="#ef4444"
                    fillOpacity={0.8}
                  >
                    <title>{haz.kind}</title>
                  </circle>
                ))}
                {scenario.items
                  .filter((item) => !npcInventory.has(item.id))
                  .map((item) => (
                    <circle
                      key={item.id}
                      cx={item.position.x * cell + cell / 2}
                      cy={item.position.y * cell + cell / 2}
                      r={cell / 4.2}
                      fill={item.kind === "key" ? "#facc15" : "#38bdf8"}
                    >
                      <title>{item.id}</title>
                    </circle>
                  ))}
                {scenario.npc && (
                  <rect
                    x={scenario.npc.position.x * cell + 6}
                    y={scenario.npc.position.y * cell + 6}
                    width={cell - 12}
                    height={cell - 12}
                    rx={4}
                    fill="#a855f7"
                  >
                    <title>{`NPC ${scenario.npc.id}`}</title>
                  </rect>
                )}
                <circle
                  cx={scenario.spawn.x * cell + cell / 2}
                  cy={scenario.spawn.y * cell + cell / 2}
                  r={cell / 3.2}
                  fill="#22d3ee"
                  stroke="#ffffff"
                  strokeWidth={2}
                >
                  <title>Spawn</title>
                </circle>
              </svg>
              <div className="metrics">
                <b>SEED {manifest.seed}</b>
                <b>ROOMS {scenario.rooms?.length ?? 0}</b>
                <b>SOLVABLE {manifest.validation.solvable ? "YES" : "NO"}</b>
                <b>OPTIMAL L* {manifest.validation.optimal_steps ?? "—"}</b>
                <b>DOORS {scenario.doors.map((d) => d.id).join(", ")}</b>
                <b>ITEMS {scenario.items.map((i) => i.id).join(", ")}</b>
              </div>
              <p className="services" style={{ marginTop: 10 }}>
                Hash: {manifest.world_hash} · {manifest.dimensions.x}×{manifest.dimensions.y} · attempt {manifest.generation_attempt}
              </p>
            </>
          ) : (
            <p className="empty" style={{ marginTop: 12 }}>
              Configure parameters on the right and click Generate world to preview a deterministic Rust procedural level.
            </p>
          )}
          {error && <p className="error">{error}</p>}
        </div>

        <aside>
          <div className="panel">
            <span>GENERATOR PARAMETERS</span>
            <div className="compare-controls">
              <label>
                Seed
                <input aria-label="World seed" type="number" min={0} value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
              </label>
              <label>
                Min rooms (2–5)
                <input aria-label="Min rooms" type="number" min={2} max={5} value={minRooms} onChange={(e) => setMinRooms(Number(e.target.value))} />
              </label>
              <label>
                Max rooms (2–5)
                <input aria-label="Max rooms" type="number" min={2} max={5} value={maxRooms} onChange={(e) => setMaxRooms(Number(e.target.value))} />
              </label>
              <label>
                Min width
                <input aria-label="Min width" type="number" min={5} value={minWidth} onChange={(e) => setMinWidth(Number(e.target.value))} />
              </label>
              <label>
                Max width
                <input aria-label="Max width" type="number" min={5} value={maxWidth} onChange={(e) => setMaxWidth(Number(e.target.value))} />
              </label>
              <label>
                Min height
                <input aria-label="Min height" type="number" min={5} value={minHeight} onChange={(e) => setMinHeight(Number(e.target.value))} />
              </label>
              <label>
                Max height
                <input aria-label="Max height" type="number" min={5} value={maxHeight} onChange={(e) => setMaxHeight(Number(e.target.value))} />
              </label>
            </div>
            <label style={{ display: "flex", alignItems: "center", gap: 8, margin: "8px 0" }}>
              <input
                aria-label="Multi-key lock chain"
                type="checkbox"
                checked={multiKeyChain}
                onChange={(e) => setMultiKeyChain(e.target.checked)}
                style={{ minWidth: "auto" }}
              />
              Multi-key lock chain (2- or 3-stage + NPC trade)
            </label>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8, margin: "10px 0" }}>
              {ALL_HAZARDS.map((kind) => (
                <label key={kind} style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 12 }}>
                  <input
                    type="checkbox"
                    checked={hazards.includes(kind)}
                    onChange={() => toggleHazard(kind)}
                    style={{ minWidth: "auto" }}
                  />
                  {kind}
                </label>
              ))}
            </div>
            <button type="button" disabled={loading} onClick={() => void generateWorld()}>
              {loading ? "Generating…" : "Generate world"}
            </button>
          </div>

          <div className="panel">
            <span>CONFIG JSON</span>
            <pre style={{ fontSize: 11, overflow: "auto", margin: "8px 0 0", color: "#bcd0ca" }}>
              {JSON.stringify(configPayload, null, 2)}
            </pre>
          </div>
        </aside>
      </section>
    </main>
  );
}
