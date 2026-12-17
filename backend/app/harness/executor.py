"""Tool execution engine.

Pipeline for every tool invocation (in this order, each step can stop execution):

1. registry lookup        -> unknown tools are rejected (validation failure)
2. argument validation    -> Pydantic input model
3. permission check       -> ToolPermissionPolicy (actor roles), independent of the model
4. duplicate detection    -> same tool + same args already succeeded in this session
5. approval gate          -> ApprovalPolicy; pauses with an approval request if required
6. idempotency key        -> side-effecting tools get a deterministic key; a stored
                             result for that key is returned instead of re-executing
7. crash marker           -> the call is persisted as ``running`` *before* execution
8. execution              -> circuit breaker + timeout + retry (only when safe)
9. result recording       -> facts are stamped with the call id, stats updated
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from opentelemetry import trace

from .errors import (
    AuthorizationError,
    FailureKind,
    HarnessError,
    ToolValidationError,
    classify_exception,
)
from .permissions import (
    Actor,
    ApprovalGate,
    ApprovalPolicy,
    ApprovalStatus,
    ToolPermissionPolicy,
)
from .registry import Idempotency, ToolContext, ToolRegistry, ToolResult, ToolSpec
from .retry import AttemptRecord, CircuitBreaker, RetryExhausted, retry_async
from .state import AgentState, PlanStep, StepStatus
from .store import StateStore, ToolCallRecord

tracer = trace.get_tracer("harness.executor")

EventSink = Callable[[str, dict[str, Any]], Awaitable[None]]
FaultHook = Callable[[str, dict[str, Any]], Awaitable[None]]


def fingerprint(tool: str, args: dict[str, Any]) -> str:
    canonical = json.dumps(args, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(f"{tool}|{canonical}".encode()).hexdigest()


def new_id() -> str:
    return uuid.uuid4().hex


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        store: StateStore,
        *,
        actor: Actor,
        permission_policy: ToolPermissionPolicy,
        approval_policy: ApprovalPolicy,
        approval_gate: ApprovalGate | None,
        services: Any = None,
        breakers: dict[str, CircuitBreaker] | None = None,
        rng: random.Random | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        fault_hook: FaultHook | None = None,
        redact: Callable[[dict[str, Any]], dict[str, Any]] = lambda d: d,
        breaker_threshold: int = 5,
        breaker_recovery_s: float = 30.0,
    ) -> None:
        self.registry = registry
        self.store = store
        self.actor = actor
        self.permission_policy = permission_policy
        self.approval_policy = approval_policy
        self.approval_gate = approval_gate
        self.services = services
        self.breakers = breakers if breakers is not None else {}
        self.rng = rng or random.Random()
        self.sleep = sleep
        self.fault_hook = fault_hook
        self.redact = redact
        self.breaker_threshold = breaker_threshold
        self.breaker_recovery_s = breaker_recovery_s

    def breaker_for(self, tool: str) -> CircuitBreaker:
        if tool not in self.breakers:
            self.breakers[tool] = CircuitBreaker(
                f"tool:{tool}",
                failure_threshold=self.breaker_threshold,
                recovery_timeout_s=self.breaker_recovery_s,
            )
        return self.breakers[tool]

    # ------------------------------------------------------------------ helpers
    async def _finish(
        self,
        record: ToolCallRecord,
        step: PlanStep,
        *,
        status: str,
        step_status: StepStatus,
        error: str | None = None,
        error_kind: str | None = None,
    ) -> ToolCallRecord:
        record.status = status
        record.error = error
        record.error_kind = error_kind
        record.finished_at = time.time()
        if record.started_at:
            record.duration_ms = round((record.finished_at - record.started_at) * 1000, 2)
        step.status = step_status
        step.tool_call_id = record.id
        step.error = error
        step.error_kind = error_kind
        await self.store.save_tool_call(record)
        return record

    # ------------------------------------------------------------------ public
    async def execute(
        self,
        state: AgentState,
        step: PlanStep,
        args: dict[str, Any],
        emit: EventSink | None = None,
    ) -> ToolCallRecord:
        emit = emit or _noop_emit
        record = ToolCallRecord(
            id=new_id(),
            session_id=state.session_id,
            step_id=step.id,
            tool=step.tool,
            args=self.redact(dict(args)),
            started_at=time.time(),
        )
        step.attempts += 1

        # 1. lookup + 2. validation
        try:
            spec = self.registry.get(step.tool)
            validated = self.registry.validate_args(step.tool, args)
        except ToolValidationError as exc:
            await emit("tool_rejected", {"step_id": step.id, "tool": step.tool, "reason": str(exc), "details": exc.details})
            return await self._finish(
                record, step, status="failed", step_status=StepStatus.FAILED,
                error=f"{exc}: {exc.details}" if exc.details else str(exc), error_kind=FailureKind.VALIDATION.value,
            )
        record.read_only = spec.read_only

        # 3. permission
        try:
            self.permission_policy.check(self.actor, spec)
        except AuthorizationError as exc:
            await emit("tool_rejected", {"step_id": step.id, "tool": spec.name, "reason": str(exc)})
            return await self._finish(
                record, step, status="failed", step_status=StepStatus.FAILED,
                error=str(exc), error_kind=FailureKind.AUTHORIZATION.value,
            )

        canonical_args = validated.model_dump(mode="json")
        fp = fingerprint(spec.name, canonical_args)
        record.fingerprint = fp

        # 4. duplicate detection (same call already succeeded in this session)
        prior_step_id = state.fingerprints.get(fp)
        if prior_step_id and prior_step_id != step.id and prior_step_id in state.results:
            record.result = {"duplicate_of_step": prior_step_id, **state.results[prior_step_id]}
            state.results[step.id] = state.results[prior_step_id]
            step.result_summary = f"Duplicate of {prior_step_id}; reused verified result"
            await emit("tool_duplicate", {"step_id": step.id, "tool": spec.name, "duplicate_of": prior_step_id})
            return await self._finish(record, step, status="duplicate", step_status=StepStatus.SUCCEEDED)

        # 5. approval gate
        if step.approval_id and self.approval_gate:
            decision = await self.approval_gate.get_decision(step.approval_id)
            record.approval_id = step.approval_id
            if decision.status == ApprovalStatus.PENDING:
                step.status = StepStatus.AWAITING_APPROVAL
                record.status = "awaiting_approval"
                await self.store.save_tool_call(record)
                return record
            if decision.status != ApprovalStatus.APPROVED:
                await emit("tool_approval_rejected", {"step_id": step.id, "tool": spec.name, "approval_id": step.approval_id, "reason": decision.reason})
                return await self._finish(
                    record, step, status="rejected", step_status=StepStatus.REJECTED,
                    error=f"Human approval {decision.status.value}: {decision.reason or 'no reason given'}",
                    error_kind=FailureKind.AUTHORIZATION.value,
                )
        else:
            requirement = self.approval_policy.evaluate(spec, validated, state.view())
            if requirement.required:
                if self.approval_gate is None:
                    return await self._finish(
                        record, step, status="failed", step_status=StepStatus.FAILED,
                        error="Approval required but no approval gate configured",
                        error_kind=FailureKind.AUTHORIZATION.value,
                    )
                approval_id = await self.approval_gate.request(
                    session_id=state.session_id,
                    step_id=step.id,
                    tool_call_id=record.id,
                    spec=spec,
                    args=canonical_args,
                    requirement=requirement,
                    state_view=state.view(),
                )
                step.approval_id = approval_id
                step.status = StepStatus.AWAITING_APPROVAL
                record.approval_id = approval_id
                record.status = "awaiting_approval"
                await self.store.save_tool_call(record)
                await emit("approval_requested", {"step_id": step.id, "tool": spec.name, "approval_id": approval_id, "reason": requirement.reason, "risk": requirement.risk.value})
                return record

        # 6. idempotency
        idem_key: str | None = None
        if spec.idempotency == Idempotency.KEY_REQUIRED:
            idem_key = f"{spec.name}:{state.session_id}:{fp[:32]}"
            record.idempotency_key = idem_key
            cached = await self.store.get_idempotent_result(idem_key)
            if cached is not None:
                record.result = cached
                state.results[step.id] = cached.get("data", {})
                await emit("tool_idempotent_replay", {"step_id": step.id, "tool": spec.name, "idempotency_key": idem_key})
                return await self._finish(record, step, status="duplicate", step_status=StepStatus.SUCCEEDED)

        # 7. crash marker
        record.status = "running"
        step.status = StepStatus.RUNNING
        await self.store.save_tool_call(record)
        await emit("tool_started", {"step_id": step.id, "tool": spec.name, "tool_call_id": record.id, "args": record.args})

        ctx = ToolContext(
            session_id=state.session_id,
            tool_call_id=record.id,
            step_id=step.id,
            actor=self.actor,
            scope=state.scope,
            services=self.services,
            idempotency_key=idem_key,
            approval_id=step.approval_id,
            state_view=state.view(),
        )

        # 8. execution
        result, error_exc, history = await self._run(spec, validated, ctx, emit, step)
        record.attempts = len(history) + (1 if error_exc is None else 0)
        record.attempt_log = [a.__dict__ for a in history]
        spec.stats.calls += 1
        spec.stats.retries += max(0, len(history) - (0 if error_exc is None else 1))
        state.retries += max(0, len(history) - (0 if error_exc is None else 1))
        record.finished_at = time.time()
        spec.stats.total_duration_ms += (record.finished_at - record.started_at) * 1000

        if error_exc is not None:
            kind = classify_exception(error_exc)
            if isinstance(error_exc, (asyncio.TimeoutError, TimeoutError)):
                spec.stats.timeouts += 1
                message = f"Tool '{spec.name}' timed out after {spec.timeout_s}s"
            else:
                message = str(error_exc) or type(error_exc).__name__
            spec.stats.failures += 1
            await emit("tool_failed", {"step_id": step.id, "tool": spec.name, "tool_call_id": record.id, "error": message, "error_kind": kind.value, "attempts": record.attempts})
            if step.approval_id and self.approval_gate:
                await self.approval_gate.mark_executed(step.approval_id, record.id, False)
            return await self._finish(
                record, step, status="failed", step_status=StepStatus.FAILED, error=message, error_kind=kind.value
            )

        assert result is not None
        for fact in result.facts:
            fact.source_tool = spec.name
            fact.source_call_id = record.id
        spec.stats.successes += 1
        record.result = result.model_dump(mode="json")
        record.verified = result.verified
        state.results[step.id] = result.data
        state.add_facts(result.facts)
        state.fingerprints[fp] = step.id
        step.result_summary = result.summary or None
        if idem_key:
            await self.store.save_idempotent_result(idem_key, record.result)
        if step.approval_id and self.approval_gate:
            await self.approval_gate.mark_executed(step.approval_id, record.id, True)
        await emit("tool_completed", {
            "step_id": step.id, "tool": spec.name, "tool_call_id": record.id,
            "summary": result.summary, "verified": result.verified, "attempts": record.attempts,
            "duration_ms": round((record.finished_at - record.started_at) * 1000, 2),
            "output": _truncate(result.data),
        })
        return await self._finish(record, step, status="succeeded", step_status=StepStatus.SUCCEEDED)

    async def _run(
        self, spec: ToolSpec, validated: Any, ctx: ToolContext, emit: EventSink, step: PlanStep
    ) -> tuple[ToolResult | None, BaseException | None, list[AttemptRecord]]:
        breaker = self.breaker_for(spec.name)

        async def attempt() -> ToolResult:
            async def call() -> ToolResult:
                if self.fault_hook:
                    await self.fault_hook(spec.name, {"step_id": step.id, "session_id": ctx.session_id})
                return await spec.handler(validated, ctx)

            result = await breaker.call(lambda: asyncio.wait_for(call(), timeout=spec.timeout_s))
            if not isinstance(result, ToolResult):
                raise HarnessError(f"Tool '{spec.name}' returned {type(result).__name__}, expected ToolResult")
            return result

        async def on_retry(rec: AttemptRecord) -> None:
            await emit("tool_retry", {"step_id": step.id, "tool": spec.name, "attempt": rec.attempt, "error": rec.error, "error_kind": rec.error_kind, "delay_s": round(rec.delay_s, 3)})

        with tracer.start_as_current_span(f"tool.{spec.name}") as span:
            span.set_attribute("tool.name", spec.name)
            span.set_attribute("tool.read_only", spec.read_only)
            span.set_attribute("agent.session_id", ctx.session_id)
            try:
                result, history = await retry_async(
                    attempt, spec.retry_policy, rng=self.rng, sleep=self.sleep, on_retry=on_retry
                )
                span.set_attribute("tool.attempts", len(history) + 1)
                return result, None, history
            except RetryExhausted as exc:
                span.set_attribute("tool.attempts", len(exc.attempts))
                span.record_exception(exc.last_exc)
                return None, exc.last_exc, exc.attempts
            except Exception as exc:  # noqa: BLE001 - classified by caller
                span.record_exception(exc)
                return None, exc, [AttemptRecord(1, classify_exception(exc).value, str(exc)[:300], 0.0, time.time())]

    async def execute_batch(
        self,
        state: AgentState,
        items: list[tuple[PlanStep, dict[str, Any]]],
        emit: EventSink | None = None,
    ) -> list[ToolCallRecord]:
        """Run independent read-only steps concurrently, side-effecting steps one by one.

        Side-effecting steps stop at the first approval wait: later writes stay pending
        so that nothing with side effects runs ahead of a human decision.
        """
        reads = [(s, a) for s, a in items if self._is_read_only(s.tool)]
        writes = [(s, a) for s, a in items if not self._is_read_only(s.tool)]
        records: list[ToolCallRecord] = []
        semaphore = asyncio.Semaphore(state.limits.max_parallel_tools)

        async def run_read(step: PlanStep, args: dict[str, Any]) -> ToolCallRecord:
            async with semaphore:
                return await self.execute(state, step, args, emit)

        if reads:
            records.extend(await asyncio.gather(*(run_read(s, a) for s, a in reads)))
        for step, args in writes:
            rec = await self.execute(state, step, args, emit)
            records.append(rec)
            if rec.status == "awaiting_approval":
                break
        return records

    def _is_read_only(self, tool: str) -> bool:
        return self.registry.has(tool) and self.registry.get(tool).read_only


async def _noop_emit(_type: str, _payload: dict[str, Any]) -> None:
    return None


def _truncate(data: Any, limit: int = 4000) -> Any:
    text = json.dumps(data, default=str)
    if len(text) <= limit:
        return data
    return {"_truncated": True, "preview": text[:limit]}
