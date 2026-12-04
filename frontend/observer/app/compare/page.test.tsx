import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import CompareReplaysPage, { findFirstDivergenceStep } from "./page";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("CompareReplaysPage", () => {
  it("detects the exact first divergence step between two trajectories", () => {
    const f0 = { run_id: "a", step: 0, width: 5, height: 5, done: false, agent: { position: { x: 1, y: 1 }, health: 100, energy: 100, hydration: 100 }, metrics: { normalized_score: 0, invalid_actions: 0 } };
    const f1a = { ...f0, step: 1, agent: { ...f0.agent, position: { x: 2, y: 1 } } };
    const f1b = { ...f0, step: 1, agent: { ...f0.agent, position: { x: 1, y: 2 } } };
    expect(findFirstDivergenceStep([f0, f1a], [f0, f1a])).toBeNull();
    expect(findFirstDivergenceStep([f0, f1a], [f0, f1b])).toBe(1);
  });

  it("loads replays and highlights divergence step", async () => {
    const baseFrame = { width: 5, height: 5, done: true, terminal_reason: "escaped", agent: { position: { x: 1, y: 1 }, health: 100, energy: 90, hydration: 90 }, metrics: { normalized_score: 80, invalid_actions: 0 } };
    const replays = [
      { seed: 42, scenario_id: "survival_room", snapshot: { ...baseFrame, run_id: "run-left-1", step: 1 }, timeline: [{ ...baseFrame, run_id: "run-left-1", step: 0 }, { ...baseFrame, run_id: "run-left-1", step: 1, agent: { ...baseFrame.agent, position: { x: 2, y: 1 } } }] },
      { seed: 42, scenario_id: "survival_room", snapshot: { ...baseFrame, run_id: "run-right-2", step: 1 }, timeline: [{ ...baseFrame, run_id: "run-right-2", step: 0 }, { ...baseFrame, run_id: "run-right-2", step: 1, agent: { ...baseFrame.agent, position: { x: 1, y: 2 } } }] },
    ];
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: true, json: async () => replays })));
    render(<CompareReplaysPage />);
    await waitFor(() => expect(screen.getByText(/Jump to divergence \(step 1\)/i)).toBeInTheDocument());
    expect(screen.getAllByRole("img")).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Play" })).toBeInTheDocument();
    expect(screen.getByText(/Step 0 \/ 1/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByText(/Step 1 \/ 1/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(screen.getByText(/Step 0 \/ 1/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: " ", code: "Space" });
    expect(screen.getByRole("button", { name: "Pause" })).toBeInTheDocument();
  });
});
