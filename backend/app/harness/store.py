"""Persistence protocol for the harness plus an in-memory implementation.

The runtime depends only on this protocol, which keeps the harness independent of
MongoDB. SupportFlow provides a MongoDB implementation (app.agent.store).
"""

from __future__ import annotations

import copy
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from .errors import ConcurrencyError
from .state import AgentState


class ToolCallRecord(BaseModel):
    id: str
    session_id: str
    step_id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # pending|running|succeeded|failed|awaiting_approval|duplicate|rejected|interrupted
    attempts: int = 0
    attempt_log: list[dict[str, Any]] = Field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    error_kind: str | None = None
    idempotency_key: str | None = None
    fingerprint: str | None = None
    approval_id: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    duration_ms: float | None = None
    read_only: bool = True
    verified: bool | None = None


class StateStore(Protocol):
    async def save_state(self, state: AgentState) -> None:
        """Persist with optimistic concurrency: raises ConcurrencyError on version clash."""

    async def load_state(self, session_id: str) -> AgentState: ...

    async def record_event(self, session_id: str, event_type: str, payload: dict[str, Any]) -> None: ...

    async def save_tool_call(self, record: ToolCallRecord) -> None: ...

    async def list_tool_calls(self, session_id: str) -> list[ToolCallRecord]: ...

    async def get_idempotent_result(self, key: str) -> dict[str, Any] | None: ...

    async def save_idempotent_result(self, key: str, result: dict[str, Any]) -> None: ...


class InMemoryStateStore:
    """Reference implementation used by harness unit tests and embedders."""

    def __init__(self) -> None:
        self.states: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.tool_calls: dict[str, ToolCallRecord] = {}
        self.idempotency: dict[str, dict[str, Any]] = {}

    async def save_state(self, state: AgentState) -> None:
        existing = self.states.get(state.session_id)
        if existing is not None and existing["version"] != state.version:
            raise ConcurrencyError(
                f"Session {state.session_id} version {state.version} != stored {existing['version']}"
            )
        state.version += 1
        self.states[state.session_id] = copy.deepcopy(state.model_dump(mode="json"))

    async def load_state(self, session_id: str) -> AgentState:
        return AgentState.model_validate(copy.deepcopy(self.states[session_id]))

    async def record_event(self, session_id: str, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append({"session_id": session_id, "type": event_type, "payload": payload, "at": time.time()})

    async def save_tool_call(self, record: ToolCallRecord) -> None:
        self.tool_calls[record.id] = record.model_copy(deep=True)

    async def list_tool_calls(self, session_id: str) -> list[ToolCallRecord]:
        return [r for r in self.tool_calls.values() if r.session_id == session_id]

    async def get_idempotent_result(self, key: str) -> dict[str, Any] | None:
        return self.idempotency.get(key)

    async def save_idempotent_result(self, key: str, result: dict[str, Any]) -> None:
        self.idempotency.setdefault(key, result)

    def event_types(self, session_id: str | None = None) -> list[str]:
        return [e["type"] for e in self.events if session_id is None or e["session_id"] == session_id]
