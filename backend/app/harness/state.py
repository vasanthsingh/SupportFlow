"""Agent state: lifecycle state machine, plan model and the serializable AgentState.

Everything needed to resume a session lives in AgentState, so any worker can pick a
session up from its last persisted version.
"""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, Field

from .registry import Fact


# ================================================================ lifecycle
class AgentStatus(StrEnum):
    QUEUED = "QUEUED"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    RETRYING = "RETRYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATES: frozenset[AgentStatus] = frozenset(
    {AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.CANCELLED}
)

# States in which a worker is actively executing the session. If a session is found
# in one of these states without a live worker lease, the worker crashed mid-run.
ACTIVE_STATES: frozenset[AgentStatus] = frozenset(
    {AgentStatus.PLANNING, AgentStatus.RUNNING, AgentStatus.RETRYING}
)

ALLOWED_TRANSITIONS: dict[AgentStatus, frozenset[AgentStatus]] = {
    AgentStatus.QUEUED: frozenset(
        {AgentStatus.PLANNING, AgentStatus.CANCELLED, AgentStatus.FAILED}
    ),
    AgentStatus.PLANNING: frozenset(
        {
            AgentStatus.RUNNING,
            AgentStatus.RETRYING,
            AgentStatus.COMPLETED,
            AgentStatus.FAILED,
            AgentStatus.CANCELLED,
        }
    ),
    AgentStatus.RUNNING: frozenset(
        {
            AgentStatus.PLANNING,  # dynamic replanning
            AgentStatus.WAITING_FOR_APPROVAL,
            AgentStatus.RETRYING,
            AgentStatus.COMPLETED,
            AgentStatus.FAILED,
            AgentStatus.CANCELLED,
        }
    ),
    AgentStatus.WAITING_FOR_APPROVAL: frozenset(
        {
            AgentStatus.RUNNING,
            AgentStatus.PLANNING,
            AgentStatus.CANCELLED,
            AgentStatus.FAILED,
        }
    ),
    AgentStatus.RETRYING: frozenset(
        {
            AgentStatus.PLANNING,
            AgentStatus.RUNNING,
            AgentStatus.WAITING_FOR_APPROVAL,
            AgentStatus.FAILED,
            AgentStatus.CANCELLED,
        }
    ),
    AgentStatus.COMPLETED: frozenset(),
    # A failed session may be explicitly retried by an operator (safe resume).
    AgentStatus.FAILED: frozenset({AgentStatus.RETRYING}),
    AgentStatus.CANCELLED: frozenset(),
}


class InvalidTransitionError(RuntimeError):
    def __init__(self, current: AgentStatus, target: AgentStatus) -> None:
        super().__init__(f"Illegal agent state transition {current} -> {target}")
        self.current = current
        self.target = target


def can_transition(current: AgentStatus, target: AgentStatus) -> bool:
    return target in ALLOWED_TRANSITIONS[current]


def assert_transition(current: AgentStatus, target: AgentStatus) -> None:
    if not can_transition(current, target):
        raise InvalidTransitionError(current, target)


def is_terminal(status: AgentStatus) -> bool:
    return status in TERMINAL_STATES


# ================================================================ plans
class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    BLOCKED = "blocked"
    AWAITING_APPROVAL = "awaiting_approval"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


DONE_OK = {StepStatus.SUCCEEDED}
DONE_NOT_OK = {
    StepStatus.FAILED,
    StepStatus.SKIPPED,
    StepStatus.BLOCKED,
    StepStatus.REJECTED,
    StepStatus.CANCELLED,
}


class PlanStep(BaseModel):
    id: str
    description: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    bindings: dict[str, str] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    optional: bool = False
    rationale: str = ""
    tool_call_id: str | None = None
    approval_id: str | None = None
    result_summary: str | None = None
    error: str | None = None
    error_kind: str | None = None
    attempts: int = 0
    added_in_revision: int = 0


class Plan(BaseModel):
    goal: str
    steps: list[PlanStep] = Field(default_factory=list)
    revision: int = 0
    created_by: str = "planner"
    rationale: str = ""

    def get(self, step_id: str) -> PlanStep:
        for step in self.steps:
            if step.id == step_id:
                return step
        raise KeyError(step_id)

    def has(self, step_id: str) -> bool:
        return any(s.id == step_id for s in self.steps)

    def next_step_id(self) -> str:
        return f"s{len(self.steps) + 1}"

    def resolve_dependencies(self) -> list[PlanStep]:
        """Skip pending steps whose dependencies cannot succeed. Returns skipped steps."""
        skipped: list[PlanStep] = []
        changed = True
        while changed:
            changed = False
            for step in self.steps:
                if step.status != StepStatus.PENDING:
                    continue
                for dep in step.depends_on:
                    if not self.has(dep):
                        continue
                    dep_status = self.get(dep).status
                    if dep_status in DONE_NOT_OK:
                        step.status = StepStatus.SKIPPED
                        step.error = f"dependency {dep} ended as {dep_status.value}"
                        skipped.append(step)
                        changed = True
                        break
        return skipped

    def ready_steps(self) -> list[PlanStep]:
        self.resolve_dependencies()
        ready = []
        for step in self.steps:
            if step.status != StepStatus.PENDING:
                continue
            if all(not self.has(d) or self.get(d).status in DONE_OK for d in step.depends_on):
                ready.append(step)
        return ready

    def pending(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status == StepStatus.PENDING]

    def by_status(self, *statuses: StepStatus) -> list[PlanStep]:
        return [s for s in self.steps if s.status in statuses]

    def steps_for_tool(self, tool: str) -> list[PlanStep]:
        return [s for s in self.steps if s.tool == tool]

    def progress(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.steps:
            out[s.status.value] = out.get(s.status.value, 0) + 1
        out["total"] = len(self.steps)
        return out


class ProposedStep(BaseModel):
    """A step as proposed by a planner, before validation against the registry."""

    id: str | None = None
    description: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    bindings: dict[str, str] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    optional: bool = False
    rationale: str = ""


class PlanUpdate(BaseModel):
    add_steps: list[ProposedStep] = Field(default_factory=list)
    cancel_steps: list[str] = Field(default_factory=list)
    complete: bool = False
    reason: str = ""
    assumptions: list[str] = Field(default_factory=list)


class Planner(Protocol):
    async def initial_plan(self, state: Any) -> Plan: ...

    async def replan(self, state: Any, trigger: str) -> PlanUpdate: ...


def resolve_path(root: dict[str, Any], path: str) -> Any:
    """Resolve 'a.b.0.c' against nested dicts/lists. Raises KeyError when missing."""
    current: Any = root
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                raise KeyError(path)
            current = current[part]
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError) as exc:
                raise KeyError(path) from exc
        else:
            raise KeyError(path)
    if current is None:
        raise KeyError(path)
    return current


# ================================================================ state
class ExecutionLimits(BaseModel):
    max_iterations: int = Field(12, ge=1, le=100)
    max_tool_calls: int = Field(30, ge=1, le=500)
    max_duration_s: float = Field(300, gt=0, le=3600)
    token_budget: int = Field(120_000, ge=1000)
    max_replans: int = Field(12, ge=0, le=100)
    max_parallel_tools: int = Field(4, ge=1, le=32)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    llm_latency_ms: float = 0.0

    def add(self, prompt: int, completion: int, total: int, latency_ms: float) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total or (prompt + completion)
        self.llm_calls += 1
        self.llm_latency_ms += latency_ms


class AgentState(BaseModel):
    session_id: str
    agent: str
    task: dict[str, Any] = Field(default_factory=dict)
    # Data-access scope (e.g. the customer the ticket belongs to). Tools enforce it.
    scope: dict[str, Any] = Field(default_factory=dict)
    status: AgentStatus = AgentStatus.QUEUED
    plan: Plan | None = None
    # step_id -> tool result data (verified information only)
    results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    facts: list[Fact] = Field(default_factory=list)
    # Things the agent inferred but did not verify with a tool.
    assumptions: list[str] = Field(default_factory=list)
    notes: dict[str, Any] = Field(default_factory=dict)
    # fingerprint(tool+args) -> step_id of the successful call (duplicate detection)
    fingerprints: dict[str, str] = Field(default_factory=dict)
    iteration: int = 0
    tool_calls: int = 0
    replans: int = 0
    retries: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    limits: ExecutionLimits = Field(default_factory=ExecutionLimits)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    degraded: bool = False
    degraded_reasons: list[str] = Field(default_factory=list)
    started_at: float | None = None
    finished_at: float | None = None
    # Active run time accumulated across resumptions (approval waits are excluded).
    active_seconds: float = 0.0
    outcome: str | None = None
    result: dict[str, Any] | None = None
    failure: dict[str, Any] | None = None
    version: int = 0

    def add_facts(self, facts: list[Fact]) -> None:
        self.facts.extend(facts)

    def fact(self, key: str, default: Any = None) -> Any:
        for f in reversed(self.facts):
            if f.key == key:
                return f.value
        return default

    def facts_map(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in self.facts:
            out[f.key] = f.value
        return out

    def add_assumption(self, text: str) -> None:
        if text not in self.assumptions:
            self.assumptions.append(text)

    def mark_degraded(self, reason: str) -> None:
        self.degraded = True
        if reason not in self.degraded_reasons:
            self.degraded_reasons.append(reason)

    def record_error(self, where: str, payload: dict[str, Any]) -> None:
        self.errors.append({"where": where, "at": time.time(), **payload})
        self.errors = self.errors[-50:]

    def view(self) -> dict[str, Any]:
        """Read-only projection handed to tools, planners and approval rules."""
        return {
            "session_id": self.session_id,
            "task": self.task,
            "scope": self.scope,
            "facts": self.facts_map(),
            "fact_list": [f.model_dump() for f in self.facts],
            "notes": self.notes,
            "results": self.results,
            "assumptions": list(self.assumptions),
            "plan": self.plan.model_dump() if self.plan else None,
        }
