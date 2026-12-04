"""Hierarchical Manager-Worker controller pairing subgoal planning with fast low-level policies."""
from __future__ import annotations

import time
from enum import StrEnum
from typing import Any

from .action_candidates import public_action_candidates
from .schemas import ActionRequest, AgentDecision, AgentMetadata, PlannerMetadata


class Subgoal(StrEnum):
    EXPLORE = "explore"
    ACQUIRE_KEY = "acquire_key"
    UNLOCK_EXIT = "unlock_exit"
    RECOVER_VITALS = "recover_vitals"


def heuristic_subgoal_manager(observation: dict[str, Any]) -> Subgoal:
    """Fast, strictly public-observation subgoal selector (zero API key)."""
    agent = observation.get("agent", {})
    health = int(agent.get("health", 100))
    energy = int(agent.get("energy", 100))
    hydration = int(agent.get("hydration", 100))
    inventory = [str(i) for i in agent.get("inventory", [])]
    has_key = any("key" in item.lower() for item in inventory)
    has_consumable = any(item for item in inventory if "key" not in item.lower())

    if (health <= 40 or energy <= 25 or hydration <= 25) and has_consumable:
        return Subgoal.RECOVER_VITALS
    if has_key:
        return Subgoal.UNLOCK_EXIT

    for cell in observation.get("visible_cells", []):
        for entity in cell.get("entities", []):
            if entity.get("type") == "item" and "key" in str(entity.get("id", "")).lower():
                return Subgoal.ACQUIRE_KEY
    return Subgoal.EXPLORE


class HierarchicalController:
    """Two-level embodied controller: Manager picks Subgoal every K steps, Worker acts at >1kHz."""

    name = "hierarchical_controller"

    def __init__(
        self,
        worker: Any,
        *,
        manager_fn: Any = heuristic_subgoal_manager,
        manager_interval: int = 5,
    ) -> None:
        if manager_interval < 1:
            raise ValueError("manager_interval must be >= 1")
        self.worker = worker
        self.manager_fn = manager_fn
        self.manager_interval = manager_interval
        self.active_subgoal: Subgoal = Subgoal.EXPLORE
        self._step_count = 0
        self.manager_calls = 0

    def reset(self, seed: int | None = None) -> None:
        self._step_count = 0
        self.manager_calls = 0
        self.active_subgoal = Subgoal.EXPLORE
        if hasattr(self.worker, "reset"):
            self.worker.reset(seed)

    def _subgoal_override_action(self, observation: dict[str, Any]) -> ActionRequest | None:
        candidates = public_action_candidates(observation)
        if self.active_subgoal == Subgoal.RECOVER_VITALS:
            for act in candidates:
                if act.type == "use_item" and act.item_id and "key" not in act.item_id.lower():
                    return act
        elif self.active_subgoal == Subgoal.ACQUIRE_KEY:
            for act in candidates:
                if act.type == "pickup":
                    return act
        elif self.active_subgoal == Subgoal.UNLOCK_EXIT:
            for act in candidates:
                if act.type == "open":
                    return act
        return None

    def decide(self, observation: dict[str, Any]) -> AgentDecision:
        started = time.perf_counter()
        if self._step_count % self.manager_interval == 0:
            self.active_subgoal = self.manager_fn(observation)
            self.manager_calls += 1
        self._step_count += 1

        action = self._subgoal_override_action(observation)
        if action is None:
            if hasattr(self.worker, "act_greedy"):
                action = self.worker.act_greedy(observation)
            elif hasattr(self.worker, "act"):
                action = self.worker.act(observation)
            else:
                action = self.worker.choose_action(observation)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return AgentDecision(
            action=action,
            decision_summary=f"Hierarchical subgoal={self.active_subgoal.value} -> {action.type}.",
            agent_metadata=AgentMetadata(
                planner=PlannerMetadata(
                    name=self.name,
                    expanded_nodes=self.manager_calls,
                    planning_time_ms=round(elapsed_ms, 4),
                )
            ),
        )

    def act(self, observation: dict[str, Any]) -> ActionRequest:
        return self.decide(observation).action

    def choose_action(self, observation: dict[str, Any]) -> ActionRequest:
        return self.act(observation)


class LLMSubgoalManager:
    """Budgeted high-level LLM subgoal planner with deterministic heuristic fallback.

    Calls a provided LLM callable ``llm_fn(observation) -> (subgoal_text, tokens_used)``
    only within ``max_calls`` and ``max_tokens`` budgets; falls back cleanly to
    ``heuristic_subgoal_manager`` on exhaustion or malformed output.
    """

    def __init__(
        self,
        llm_fn: Any | None = None,
        *,
        max_calls: int = 20,
        max_tokens: int = 10_000,
    ) -> None:
        self.llm_fn = llm_fn
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.calls_used = 0
        self.tokens_used = 0
        self.fallback_count = 0

    def __call__(self, observation: dict[str, Any]) -> Subgoal:
        if self.llm_fn is None or self.calls_used >= self.max_calls or self.tokens_used >= self.max_tokens:
            self.fallback_count += 1
            return heuristic_subgoal_manager(observation)
        try:
            raw_text, tokens = self.llm_fn(observation)
            self.calls_used += 1
            self.tokens_used += max(0, int(tokens))
            normalized = str(raw_text).strip().lower()
            for goal in Subgoal:
                if goal.value in normalized:
                    return goal
        except Exception:
            pass
        self.fallback_count += 1
        return heuristic_subgoal_manager(observation)
