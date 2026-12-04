"""Headless zero-dependency SVG & ASCII rollout trajectory renderer."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def render_replay_to_svg(replay: dict[str, Any], output_path: Path, *, cell_px: int = 32) -> Path:
    """Render a persisted Rust replay JSON (timeline + snapshot) into a standalone SVG.

    Draws walls, floor, doors, items, hazards, NPC, and the agent's full trajectory
    path from spawn (green) to terminal position (blue/red) without needing a browser.
    """
    timeline = replay.get("timeline")
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("replay must contain a non-empty timeline")
    final = timeline[-1]
    width = int(final.get("width", 12))
    height = int(final.get("height", 8))
    svg_w = width * cell_px
    svg_h = height * cell_px + 28

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">',
        f'<rect width="{svg_w}" height="{svg_h}" fill="#0f172a"/>',
    ]

    # Floor & walls
    walls = {
        (int(w["x"]), int(w["y"]))
        for w in final.get("walls", [])
        if isinstance(w, dict) and "x" in w and "y" in w
    }
    for y in range(height):
        for x in range(width):
            fill = "#334155" if (x, y) in walls else "#1e293b"
            parts.append(
                f'<rect x="{x * cell_px + 1}" y="{y * cell_px + 1}" width="{cell_px - 2}" height="{cell_px - 2}" rx="3" fill="{fill}"/>'
            )

    # Doors, items, hazards
    for door in final.get("doors", []):
        pos = door.get("position", {})
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            color = "#22c55e" if door.get("open") else ("#eab308" if door.get("is_exit") else "#f97316")
            parts.append(
                f'<rect x="{int(pos["x"]) * cell_px + 4}" y="{int(pos["y"]) * cell_px + 4}" width="{cell_px - 8}" height="{cell_px - 8}" rx="4" fill="{color}"/>'
            )
    for item in final.get("items", []):
        pos = item.get("position", {})
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            cx = int(pos["x"]) * cell_px + cell_px // 2
            cy = int(pos["y"]) * cell_px + cell_px // 2
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{cell_px // 4}" fill="#38bdf8"/>')
    for hazard in final.get("hazards", []):
        pos = hazard.get("position", {})
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            cx = int(pos["x"]) * cell_px + cell_px // 2
            cy = int(pos["y"]) * cell_px + cell_px // 2
            color = "#ef4444" if hazard.get("active", True) else "#64748b"
            parts.append(f'<circle cx="{cx}" cy="{cy}" r="{cell_px // 3}" fill="{color}" fill-opacity="0.75"/>')

    # Agent path polyline across timeline frames
    points: list[str] = []
    for frame in timeline:
        agent = frame.get("agent", {})
        pos = agent.get("position", {}) if isinstance(agent, dict) else {}
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            px = int(pos["x"]) * cell_px + cell_px // 2
            py = int(pos["y"]) * cell_px + cell_px // 2
            points.append(f"{px},{py}")
    if len(points) >= 2:
        parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="#a855f7" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    if points:
        sx, sy = points[0].split(",")
        ex, ey = points[-1].split(",")
        parts.append(f'<circle cx="{sx}" cy="{sy}" r="6" fill="#4ade80" stroke="#0f172a" stroke-width="2"/>')
        end_color = "#22d3ee" if final.get("terminal_reason") == "escaped" else "#fb7185"
        parts.append(f'<circle cx="{ex}" cy="{ey}" r="7" fill="{end_color}" stroke="#ffffff" stroke-width="2"/>')

    label = f"run={final.get('run_id', 'unknown')} | steps={final.get('step', len(timeline) - 1)} | outcome={final.get('terminal_reason') or 'running'}"
    parts.append(
        f'<text x="8" y="{svg_h - 8}" fill="#e2e8f0" font-family="monospace" font-size="11">{label}</text>'
    )
    parts.append("</svg>\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path


def render_replay_to_animated_svg(
    replay: dict[str, Any],
    output_path: Path,
    *,
    cell_px: int = 32,
    fps: float = 4.0,
) -> Path:
    """Render a self-contained CSS-animated step-by-step SVG rollout with HUD vitals."""
    timeline = replay.get("timeline")
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("replay must contain a non-empty timeline")
    if fps <= 0:
        raise ValueError("fps must be positive")
    first = timeline[0]
    width = int(first.get("width", 12))
    height = int(first.get("height", 8))
    svg_w = width * cell_px
    svg_h = height * cell_px + 32
    n_frames = len(timeline)
    total_sec = max(0.5, n_frames / fps)

    walls = {
        (int(w["x"]), int(w["y"]))
        for w in first.get("walls", [])
        if isinstance(w, dict) and "x" in w and "y" in w
    }
    styles = [
        f".f {{ opacity: 0; animation: step-show {total_sec:.2f}s steps(1, end) infinite; }}",
        f"@keyframes step-show {{ 0% {{ opacity: 1; }} {100.0 / n_frames:.4f}% {{ opacity: 0; }} 100% {{ opacity: 0; }} }}",
    ]
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">',
        f"<style>{' '.join(styles)}</style>",
        f'<rect width="{svg_w}" height="{svg_h}" fill="#0f172a"/>',
    ]
    for y in range(height):
        for x in range(width):
            fill = "#334155" if (x, y) in walls else "#1e293b"
            parts.append(
                f'<rect x="{x * cell_px + 1}" y="{y * cell_px + 1}" width="{cell_px - 2}" height="{cell_px - 2}" rx="3" fill="{fill}"/>'
            )

    for idx, frame in enumerate(timeline):
        delay = (idx / n_frames) * total_sec
        parts.append(f'<g class="f" style="animation-delay: {delay:.3f}s">')
        for door in frame.get("doors", []):
            pos = door.get("position", {})
            if isinstance(pos, dict) and "x" in pos and "y" in pos:
                color = "#22c55e" if door.get("open") else ("#eab308" if door.get("is_exit") else "#f97316")
                parts.append(
                    f'<rect x="{int(pos["x"]) * cell_px + 4}" y="{int(pos["y"]) * cell_px + 4}" width="{cell_px - 8}" height="{cell_px - 8}" rx="4" fill="{color}"/>'
                )
        for item in frame.get("items", []):
            pos = item.get("position", {})
            if isinstance(pos, dict) and "x" in pos and "y" in pos:
                parts.append(
                    f'<circle cx="{int(pos["x"]) * cell_px + cell_px // 2}" cy="{int(pos["y"]) * cell_px + cell_px // 2}" r="{cell_px // 4}" fill="#38bdf8"/>'
                )
        agent = frame.get("agent", {})
        pos = agent.get("position", {}) if isinstance(agent, dict) else {}
        if isinstance(pos, dict) and "x" in pos and "y" in pos:
            parts.append(
                f'<circle cx="{int(pos["x"]) * cell_px + cell_px // 2}" cy="{int(pos["y"]) * cell_px + cell_px // 2}" r="{cell_px // 3}" fill="#a855f7" stroke="#ffffff" stroke-width="2"/>'
            )
        hud = (
            f"step {frame.get('step', idx)}/{n_frames - 1} | "
            f"HP {agent.get('health', '?')} EN {agent.get('energy', '?')} HY {agent.get('hydration', '?')} | "
            f"{frame.get('terminal_reason') or 'running'}"
        )
        parts.append(f'<text x="8" y="{svg_h - 10}" fill="#e2e8f0" font-family="monospace" font-size="11">{hud}</text>')
        parts.append("</g>")

    parts.append("</svg>\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path
