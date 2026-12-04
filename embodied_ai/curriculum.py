"""Difficulty curriculum scheduling over procedural world generator configs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .paths import ROOT


@dataclass(frozen=True)
class CurriculumTier:
    """One named difficulty stage backed by a deterministic Rust generator config."""

    name: str
    generator_config: dict[str, Any]
    promote_threshold: float = 0.7
    min_episodes: int = 10

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tier name must be non-empty")
        if not 0.0 < self.promote_threshold <= 1.0:
            raise ValueError("promote_threshold must be in (0, 1]")
        if self.min_episodes < 1:
            raise ValueError("min_episodes must be >= 1")


def default_curriculum_tiers() -> list[CurriculumTier]:
    """Load the checked-in 3-tier procedural curriculum (compact -> two-room -> three-room)."""
    specs = [
        ("tier-1-compact", ROOT / "configs" / "generator" / "compact-v1.json", 0.65),
        ("tier-2-two-room", ROOT / "configs" / "generator" / "two-room-v1.json", 0.70),
        ("tier-3-three-room", ROOT / "configs" / "generator" / "three-room-v1.json", 0.75),
    ]
    tiers: list[CurriculumTier] = []
    for name, path, threshold in specs:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        tiers.append(CurriculumTier(name=name, generator_config=cfg, promote_threshold=threshold))
    return tiers


class CurriculumScheduler:
    """Tracks rolling episode outcomes and advances difficulty tiers automatically."""

    def __init__(self, tiers: list[CurriculumTier] | None = None, *, window_size: int = 20) -> None:
        self.tiers = tiers if tiers is not None else default_curriculum_tiers()
        if not self.tiers:
            raise ValueError("curriculum requires at least one tier")
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self._tier_index = 0
        self._outcomes: list[bool] = []
        self._episodes_in_tier = 0

    @property
    def current_tier(self) -> CurriculumTier:
        return self.tiers[self._tier_index]

    @property
    def tier_index(self) -> int:
        return self._tier_index

    @property
    def rolling_success_rate(self) -> float:
        if not self._outcomes:
            return 0.0
        window = self._outcomes[-self.window_size :]
        return sum(window) / len(window)

    def reset_options_for_seed(self, seed: int) -> dict[str, Any]:
        """Return authoritative ``EmbodiedEnv.reset(options=...)`` for the active tier."""
        return {"generated_world": {"seed": seed, "config": dict(self.current_tier.generator_config)}}

    def record_outcome(self, *, escaped: bool) -> bool:
        """Record one episode outcome; returns True if promoted to the next tier."""
        self._outcomes.append(bool(escaped))
        self._episodes_in_tier += 1
        tier = self.current_tier
        if (
            self._tier_index < len(self.tiers) - 1
            and self._episodes_in_tier >= tier.min_episodes
            and self.rolling_success_rate >= tier.promote_threshold
        ):
            self._tier_index += 1
            self._outcomes.clear()
            self._episodes_in_tier = 0
            return True
        return False

    def state_dict(self) -> dict[str, Any]:
        return {
            "tier_index": self._tier_index,
            "tier_name": self.current_tier.name,
            "episodes_in_tier": self._episodes_in_tier,
            "rolling_success_rate": self.rolling_success_rate,
        }


def path_efficiency(steps_taken: int, world_manifest: dict[str, Any] | None) -> float | None:
    """Compute L* / steps_taken in (0, 1] when Rust world_manifest provides optimal_steps."""
    if steps_taken < 1 or not isinstance(world_manifest, dict):
        return None
    validation = world_manifest.get("validation")
    if not isinstance(validation, dict):
        return None
    optimal = validation.get("optimal_steps")
    if not isinstance(optimal, int) or optimal < 1:
        return None
    return min(1.0, float(optimal) / float(steps_taken))
