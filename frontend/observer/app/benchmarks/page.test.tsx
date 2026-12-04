import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import BenchmarksPage, { buildRunsCsv } from "./page";

const summary = { total_runs: 2, completed_runs: 2, escaped_runs: 1, success_rate: .5, mean_steps: 6, mean_simulated_time: 7, mean_normalized_score: 60, mean_final_health: 90, mean_invalid_actions: .5, mean_hazard_damage: 2, total_provider_calls: 12, mean_provider_latency_ms: 4, total_input_tokens: 100, total_output_tokens: 20 };
const first = { run_id: "aaaaaaaa-1", step: 5, done: true, terminal_reason: "escaped", agent: { health: 100 }, metrics: { normalized_score: 80, invalid_actions: 0, hazard_damage_taken: 0 } };
const second = { run_id: "bbbbbbbb-2", step: 7, done: true, terminal_reason: "timeout", agent: { health: 80 }, metrics: { normalized_score: 40, invalid_actions: 1, hazard_damage_taken: 4 } };
const reports = {
  studies: [{
    path: "dqn/study_report.json",
    data: {
      experiment_name: "dueling-dqn-v1",
      algorithm: "dueling_dqn",
      observation_mode: "normal",
      aggregates: {
        mean_episode_return: { mean: -61, std: 1, iqm: -61, iqr: 1, ci95_low: -62, ci95_high: -60 },
        success_rate: { mean: 0.5, std: 0, iqm: 0.5, iqr: 0, ci95_low: 0.5, ci95_high: 0.5 },
        inference_hz: { mean: 5500, std: 0, iqm: 5500, iqr: 0, ci95_low: 5500, ci95_high: 5500 },
      },
      learning_curve: [
        {
          episodes_completed: 2,
          mean_episode_return: { mean: -80, std: 5, iqm: -80, iqr: 4, ci95_low: -85, ci95_high: -75 },
          success_rate: { mean: 0.25, std: 0.1, iqm: 0.25, iqr: 0.1, ci95_low: 0.1, ci95_high: 0.4 },
        },
        {
          episodes_completed: 4,
          mean_episode_return: { mean: -61, std: 1, iqm: -61, iqr: 1, ci95_low: -62, ci95_high: -60 },
          success_rate: { mean: 0.5, std: 0, iqm: 0.5, iqr: 0, ci95_low: 0.5, ci95_high: 0.5 },
        },
      ],
    },
  }],
  ood_matrices: [{ path: "ood/ood_matrix.json", data: { policy: "dueling_dqn", conditions: [{ name: "in_distribution", axis: "baseline", observation_mode: "normal", success_rate: 0.5, delta_success_rate: 0, mean_episode_return: -60, delta_mean_return: 0, invalid_action_rate: 0 }] } }],
};
const response = (body: unknown) => Promise.resolve(new Response(JSON.stringify(body), { status: 200 }));

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("compares two authoritative completed runs and displays RL study and OOD reports", async () => {
  vi.stubGlobal("fetch", vi.fn((url: string) =>
    response(
      url.endsWith("/api/benchmarks")
        ? summary
        : url.endsWith("/api/replays")
          ? []
          : url.endsWith("/api/reports")
            ? reports
            : [first, second],
    ),
  ));
  render(<BenchmarksPage />);
  await waitFor(() => expect(screen.getByText("SCORE Δ -40.0")).toBeInTheDocument());
  expect(screen.getByText("STEPS Δ 2.0")).toBeInTheDocument();
  await waitFor(() => expect(screen.getByText(/RETURN IQM -61\.00/i)).toBeInTheDocument());
  expect(screen.getByRole("img", { name: /Learning curve for dueling-dqn-v1/i })).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Curve metric"), { target: { value: "success_rate" } });
  expect(screen.getByText("50%")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Export CSV" })).not.toBeDisabled();
  expect(buildRunsCsv([first, second])).toContain("aaaaaaaa-1,5,true,escaped,100,80.00,0,0");
  expect(screen.getByText(/in_distribution: -60\.0/i)).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Right run"), { target: { value: first.run_id } });
  expect(screen.getByText("SCORE Δ 0.0")).toBeInTheDocument();
});
