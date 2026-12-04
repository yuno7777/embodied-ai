import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import WorldStudioPage from "./page";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("WorldStudioPage", () => {
  it("submits generator config to Rust and renders SVG map with L* validation", async () => {
    const manifest = {
      manifest_version: 1,
      generator_version: 1,
      seed: 42,
      world_hash: "fnv1a64:7f3aefbe77b613e3",
      dimensions: { x: 13, y: 7 },
      generation_attempt: 0,
      validation: {
        geometry_valid: true,
        spawn_valid: true,
        required_key_reachable: true,
        exit_reachable: true,
        solvable: true,
        optimal_steps: 21,
      },
      scenario: {
        id: "generated_grid_v1_42_0",
        name: "Generated Grid 42",
        width: 13,
        height: 7,
        spawn: { x: 1, y: 2 },
        goal: "Find the service key, unlock the service door, collect the vault key to unlock the vault door, retrieve the exit key, and leave.",
        walls: [{ x: 0, y: 0 }],
        items: [
          { id: "service_key", name: "Service key", kind: "key", position: { x: 2, y: 2 } },
          { id: "vault_key", name: "Vault key", kind: "key", position: { x: 5, y: 2 } },
          { id: "exit_key", name: "Exit key", kind: "key", position: { x: 9, y: 2 } },
        ],
        doors: [
          { id: "service_door", position: { x: 3, y: 3 }, locked: true, open: false, key_id: "service_key", is_exit: false },
          { id: "vault_door", position: { x: 6, y: 3 }, locked: true, open: false, key_id: "vault_key", is_exit: false },
          { id: "exit", position: { x: 12, y: 3 }, locked: true, open: false, key_id: "exit_key", is_exit: true },
        ],
        hazards: [{ id: "hazard", position: { x: 4, y: 5 }, kind: "electrical", active: true }],
        npc: { id: "guide", position: { x: 10, y: 4 }, inventory: ["medkit"] },
        rooms: [{ id: "r0", name: "Left", min: { x: 1, y: 1 }, max: { x: 2, y: 5 } }],
      },
    };
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => {
      void _url;
      void _init;
      return new Response(JSON.stringify(manifest), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<WorldStudioPage />);
    fireEvent.click(screen.getByRole("button", { name: "Generate world" }));

    await waitFor(() => expect(screen.getByRole("img", { name: /Generated world map seed 42/i })).toBeInTheDocument());
    expect(screen.getByText("OPTIMAL L* 21")).toBeInTheDocument();
    expect(screen.getByText("SOLVABLE YES")).toBeInTheDocument();
    expect(screen.getByText(/fnv1a64:7f3aefbe77b613e3/)).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const body = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(body.config.multi_key_chain).toBe(true);
  });
});
