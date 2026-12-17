"""The agent runtime: drives a session through its lifecycle.

    QUEUED -> PLANNING -> RUNNING <-> PLANNING (replan) -> ... -> COMPLETED
                              |-> WAITING_FOR_APPROVAL -> RUNNING (on decision)
                              |-> FAILED (limits, unrecoverable errors)
    interrupted (crash) -> RETRYING -> RUNNING (reconciles in-flight tool calls)

The runtime is domain-agnostic: it knows about plans, tools, approvals and limits,
not about tickets or refunds. Every transition is persisted before work continues,
so any worker can pick a session up from its last saved state.
"""

from __future__ import annotations

import time
from typing import Any, Protocol

from opentelemetry import trace

from .errors import (
    ConcurrencyError,
    ExecutionLimitExceeded,
    FailureKind,
    error_payload,
)
from .executor import ToolExecutor
from .llm import LLMCallRecord, current_llm_observer
from .permissions import ApprovalStatus
from .registry import ToolContext, ToolRegistry, ToolResult
from .state import (
    ACTIVE_STATES,
    AgentState,
    AgentStatus,
    Plan,
    Planner,
    PlanStep,
    PlanUpdate,
    StepStatus,
    assert_transition,
    can_transition,
    is_terminal,
    resolve_path,
)
from .store import StateStore

tracer = trace.get_tracer("harness.runtime")


class Finalizer(Protocol):
    async def finalize(self, state: AgentState) -> dict[str, Any]:
        """Return the final result. Must include 'outcome'. May set 'status': 'failed'."""


class CancellationSource(Protocol):
    async def cancel_requested(self, session_id: str) -> bool: ...


class AgentRuntime:
    def __init__(
        self,
        *,
        planner: Planner,
        executor: ToolExecutor,
        finalizer: Finalizer,
        store: StateStore,
        registry: ToolRegistry,
        allowed_tools: set[str] | None = None,
        cancellation: CancellationSource | None = None,
        clock: Any = time.time,
    ) -> None:
        self.planner = planner
        self.executor = executor
        self.finalizer = finalizer
        self.store = store
        self.registry = registry
        self.allowed_tools = allowed_tools
        self.cancellation = cancellation
        self.clock = clock

    # ------------------------------------------------------------ persistence
    async def emit(self, state: AgentState, event_type: str, payload: dict[str, Any] | None = None) -> None:
        await self.store.record_event(state.session_id, event_type, payload or {})

    async def save(self, state: AgentState) -> None:
        await self.store.save_state(state)

    async def transition(self, state: AgentState, target: AgentStatus, reason: str = "") -> None:
        assert_transition(state.status, target)
        previous = state.status
        state.status = target
        if target in (AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.CANCELLED):
            state.finished_at = self.clock()
        await self.save(state)
        await self.emit(state, "state_transition", {"from": previous.value, "to": target.value, "reason": reason})

    # ------------------------------------------------------------ operator actions
    async def request_retry(self, session_id: str) -> AgentState:
        """FAILED -> RETRYING. Completed steps are kept; failed/skipped ones re-run."""
        state = await self.store.load_state(session_id)
        state.notes["operator_retry"] = True
        await self.transition(state, AgentStatus.RETRYING, "operator requested retry")
        return state

    # ------------------------------------------------------------ entry point
    async def run(self, session_id: str) -> AgentState:
        state = await self.store.load_state(session_id)
        if is_terminal(state.status):
            return state

        async def observe(call: LLMCallRecord) -> None:
            state.usage.add(call.prompt_tokens, call.completion_tokens, call.total_tokens, call.latency_ms)
            await self.emit(state, "llm_call", call.__dict__)

        token = current_llm_observer.set(observe)
        run_started = self.clock()
        try:
            with tracer.start_as_current_span("agent.session") as span:
                span.set_attribute("agent.session_id", state.session_id)
                span.set_attribute("agent.name", state.agent)
                span.set_attribute("agent.start_status", state.status.value)
                ctx = span.get_span_context()
                if ctx.is_valid:
                    state.notes.setdefault("trace_ids", []).append(format(ctx.trace_id, "032x"))
                await self._drive(state, run_started)
                span.set_attribute("agent.final_status", state.status.value)
                span.set_attribute("agent.tool_calls", state.tool_calls)
                span.set_attribute("agent.total_tokens", state.usage.total_tokens)
                if state.outcome:
                    span.set_attribute("agent.outcome", state.outcome)
        finally:
            current_llm_observer.reset(token)
        return state

    async def _drive(self, state: AgentState, run_started: float) -> None:
        try:
            resumed = await self._enter(state)
            if not resumed:
                return
            await self._loop(state, run_started)
        except ExecutionLimitExceeded as exc:
            state.failure = error_payload(exc)
            state.record_error("limits", state.failure)
            await self.emit(state, "limit_exceeded", {"message": str(exc)})
            await self._finalize(state, run_started, forced_failure=True)
        except ConcurrencyError:
            # Another worker owns this session now; do not write anything further.
            raise
        except Exception as exc:  # noqa: BLE001 - every failure must be recorded
            state.failure = error_payload(exc)
            state.record_error("runtime", state.failure)
            await self.emit(state, "session_error", state.failure)
            state.active_seconds += self.clock() - run_started
            if not is_terminal(state.status):
                await self.transition(state, AgentStatus.FAILED, f"{state.failure['kind']}: {state.failure['message']}")

    # ------------------------------------------------------------ entry handling
    async def _enter(self, state: AgentState) -> bool:
        """Bring the session into RUNNING. Returns False if it must keep waiting."""
        if state.status == AgentStatus.QUEUED:
            state.started_at = self.clock()
            await self.transition(state, AgentStatus.PLANNING, "session started")
            with tracer.start_as_current_span("agent.plan.initial"):
                t0 = time.perf_counter()
                plan = await self.planner.initial_plan(state)
                plan = self._validate_plan(state, plan)
            state.plan = plan
            await self.emit(state, "plan_created", {
                "plan": plan.model_dump(mode="json"),
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            })
            await self.transition(state, AgentStatus.RUNNING, "initial plan ready")
            return True

        if state.status == AgentStatus.WAITING_FOR_APPROVAL:
            pending = state.pending_approval or {}
            gate = self.executor.approval_gate
            if gate is None or "approval_id" not in pending:
                raise RuntimeError("Session is waiting for approval but has no approval reference")
            decision = await gate.get_decision(pending["approval_id"])
            if decision.status == ApprovalStatus.PENDING:
                return False
            step = state.plan.get(pending["step_id"])  # type: ignore[union-attr]
            step.status = StepStatus.PENDING  # executor re-checks the decision itself
            state.pending_approval = None
            await self.emit(state, "approval_resolved", {
                "approval_id": decision.approval_id, "status": decision.status.value,
                "decided_by": decision.decided_by, "step_id": step.id,
            })
            await self.transition(state, AgentStatus.RUNNING, f"approval {decision.status.value}")
            return True

        if state.status in ACTIVE_STATES:
            # An operator retry of a FAILED session is requested via request_retry(),
            # which persists FAILED -> RETRYING with this marker.
            operator_retry = bool(state.notes.pop("operator_retry", False))
            if state.status != AgentStatus.RETRYING:
                reason = "operator requested retry" if operator_retry else "resuming interrupted execution"
                await self.transition(state, AgentStatus.RETRYING, reason)
            await self._recover(state, operator_retry=operator_retry)
            if state.plan is None:
                await self.transition(state, AgentStatus.PLANNING, "re-planning after recovery")
                state.plan = self._validate_plan(state, await self.planner.initial_plan(state))
            await self.transition(state, AgentStatus.RUNNING, "recovered")
            return True

        if state.status == AgentStatus.RUNNING:
            return True
        return False

    async def _recover(self, state: AgentState, *, operator_retry: bool) -> None:
        """Reconcile tool calls that were in flight when the previous worker died."""
        report: dict[str, Any] = {"requeued_steps": [], "verified_steps": [], "restored_steps": [], "reset_failed_steps": []}
        records = await self.store.list_tool_calls(state.session_id)
        for rec in records:
            if state.plan is None or not state.plan.has(rec.step_id):
                continue
            if rec.status == "succeeded" and rec.result and state.plan.get(rec.step_id).status != StepStatus.SUCCEEDED:
                # The call finished but the worker died before the state was saved: restore its result
                # from the tool-call record instead of running the tool again.
                step = state.plan.get(rec.step_id)
                result = ToolResult.model_validate(rec.result)
                state.results[step.id] = result.data
                state.add_facts(result.facts)
                if rec.fingerprint:
                    state.fingerprints[rec.fingerprint] = step.id
                step.status = StepStatus.SUCCEEDED
                step.result_summary = f"Restored: {result.summary}"
                report["restored_steps"].append(step.id)
                continue
            if rec.status != "running":
                continue
            step = state.plan.get(rec.step_id)
            spec = self.registry.get(rec.tool) if self.registry.has(rec.tool) else None
            recovered = False
            if spec and not spec.read_only and spec.verifier is not None:
                # A side effect may or may not have happened: read back instead of guessing.
                ctx = ToolContext(
                    session_id=state.session_id, tool_call_id=rec.id, step_id=rec.step_id,
                    actor=self.executor.actor, scope=state.scope, services=self.executor.services,
                    idempotency_key=rec.idempotency_key, approval_id=rec.approval_id, state_view=state.view(),
                )
                try:
                    validated = self.registry.validate_args(rec.tool, rec.args)
                    outcome = await spec.verifier(validated, ctx)
                except Exception as exc:  # noqa: BLE001
                    outcome = None
                    state.record_error("recovery_verifier", error_payload(exc))
                if outcome is not None and outcome.ok:
                    for fact in outcome.facts:
                        fact.source_tool, fact.source_call_id = rec.tool, rec.id
                    state.results[step.id] = outcome.data
                    state.add_facts(outcome.facts)
                    if rec.fingerprint:
                        state.fingerprints[rec.fingerprint] = step.id
                    rec.status, rec.verified, rec.result = "succeeded", True, outcome.model_dump(mode="json")
                    rec.finished_at = self.clock()
                    if rec.idempotency_key:
                        await self.store.save_idempotent_result(rec.idempotency_key, rec.result)
                    step.status = StepStatus.SUCCEEDED
                    step.result_summary = f"Recovered: {outcome.summary}"
                    report["verified_steps"].append(step.id)
                    recovered = True
            if not recovered:
                rec.status = "interrupted"
                rec.finished_at = self.clock()
                step.status = StepStatus.PENDING
                report["requeued_steps"].append(step.id)
            await self.store.save_tool_call(rec)

        if state.plan is not None:
            for step in state.plan.steps:
                if step.status == StepStatus.RUNNING:
                    step.status = StepStatus.PENDING
                    report["requeued_steps"].append(step.id)
                if operator_retry and step.status in (StepStatus.FAILED, StepStatus.SKIPPED, StepStatus.BLOCKED):
                    step.status = StepStatus.PENDING
                    step.error = None
                    report["reset_failed_steps"].append(step.id)
        if operator_retry:
            hook = getattr(self.planner, "on_retry", None)
            if hook is not None:
                hook(state)  # lets the planner redo phases that depend on the re-run steps
            state.failure = None
            state.outcome = None
            state.result = None
            state.finished_at = None
            state.iteration = 0  # a retry gets a fresh iteration budget
        await self.emit(state, "recovery", report)

    # ------------------------------------------------------------ main loop
    async def _loop(self, state: AgentState, run_started: float) -> None:
        assert state.plan is not None
        while True:
            if self.cancellation and await self.cancellation.cancel_requested(state.session_id):
                state.active_seconds += self.clock() - run_started
                await self.transition(state, AgentStatus.CANCELLED, "cancelled by operator")
                return
            self._check_limits(state, run_started)

            ready = state.plan.ready_steps()
            if not ready:
                update = await self._replan(state, "plan_exhausted")
                if update.complete or not state.plan.ready_steps():
                    break
                continue

            items: list[tuple[PlanStep, dict[str, Any]]] = []
            for step in ready:
                args = self._resolve_args(state, step)
                if args is None:
                    continue
                items.append((step, args))
            if not items:
                await self.save(state)
                continue

            remaining_calls = state.limits.max_tool_calls - state.tool_calls
            if remaining_calls <= 0:
                raise ExecutionLimitExceeded(f"Tool call limit of {state.limits.max_tool_calls} reached")
            items = items[:remaining_calls]

            records = await self.executor.execute_batch(
                state, items, emit=lambda t, p: self.emit(state, t, p)
            )
            state.tool_calls += sum(1 for r in records if r.status in ("succeeded", "failed"))
            state.iteration += 1
            await self.save(state)

            waiting = [r for r in records if r.status == "awaiting_approval"]
            if waiting:
                rec = waiting[0]
                state.pending_approval = {"approval_id": rec.approval_id, "step_id": rec.step_id, "tool": rec.tool}
                state.active_seconds += self.clock() - run_started
                await self.transition(state, AgentStatus.WAITING_FOR_APPROVAL, f"approval required for {rec.tool}")
                return

            trigger = "results_available"
            statuses = {r.status for r in records}
            if "failed" in statuses:
                trigger = "step_failed"
            elif "rejected" in statuses:
                trigger = "step_rejected"
            update = await self._replan(state, trigger)
            if update.complete:
                break

        await self._finalize(state, run_started)

    def _check_limits(self, state: AgentState, run_started: float) -> None:
        limits = state.limits
        if state.iteration >= limits.max_iterations:
            raise ExecutionLimitExceeded(f"Iteration limit of {limits.max_iterations} reached")
        if state.tool_calls >= limits.max_tool_calls:
            raise ExecutionLimitExceeded(f"Tool call limit of {limits.max_tool_calls} reached")
        elapsed = state.active_seconds + (self.clock() - run_started)
        if elapsed > limits.max_duration_s:
            raise ExecutionLimitExceeded(f"Execution time limit of {limits.max_duration_s}s reached")
        if state.usage.total_tokens > limits.token_budget:
            raise ExecutionLimitExceeded(f"Token budget of {limits.token_budget} exceeded")

    def _resolve_args(self, state: AgentState, step: PlanStep) -> dict[str, Any] | None:
        args = dict(step.args)
        for arg_name, path in step.bindings.items():
            try:
                args[arg_name] = resolve_path(state.results, path)
            except KeyError:
                step.status = StepStatus.BLOCKED
                step.error = f"binding '{arg_name}' <- '{path}' could not be resolved from verified results"
                step.error_kind = FailureKind.VALIDATION.value
                return None
        return args

    async def _replan(self, state: AgentState, trigger: str) -> PlanUpdate:
        assert state.plan is not None
        if state.replans >= state.limits.max_replans:
            await self.emit(state, "replan_skipped", {"reason": "replan limit reached"})
            return PlanUpdate(complete=True, reason="replan limit reached")
        await self.transition(state, AgentStatus.PLANNING, f"replanning ({trigger})")
        state.replans += 1
        t0 = time.perf_counter()
        with tracer.start_as_current_span("agent.plan.replan") as span:
            span.set_attribute("agent.replan.trigger", trigger)
            update = await self.planner.replan(state, trigger)
        added, rejected = self._apply_update(state, update)
        if added or rejected or update.cancel_steps:
            state.plan.revision += 1
        await self.emit(state, "plan_updated", {
            "trigger": trigger,
            "revision": state.plan.revision,
            "added_steps": [s.model_dump(mode="json") for s in added],
            "rejected_steps": rejected,
            "cancelled_steps": update.cancel_steps,
            "complete": update.complete,
            "reason": update.reason,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        await self.transition(state, AgentStatus.RUNNING, "plan updated")
        return update

    def _apply_update(self, state: AgentState, update: PlanUpdate) -> tuple[list[PlanStep], list[dict[str, Any]]]:
        assert state.plan is not None
        added: list[PlanStep] = []
        rejected: list[dict[str, Any]] = []
        for step_id in update.cancel_steps:
            if state.plan.has(step_id):
                step = state.plan.get(step_id)
                if step.status == StepStatus.PENDING:
                    step.status = StepStatus.CANCELLED
        for proposed in update.add_steps:
            reason = self._reject_reason(proposed.tool)
            if reason:
                rejected.append({"tool": proposed.tool, "description": proposed.description, "reason": reason})
                continue
            step_id = proposed.id if proposed.id and not state.plan.has(proposed.id) else state.plan.next_step_id()
            while state.plan.has(step_id):
                step_id = f"{step_id}x"
            step = PlanStep(
                id=step_id,
                description=proposed.description,
                tool=proposed.tool,
                args=proposed.args,
                bindings=proposed.bindings,
                depends_on=[d for d in proposed.depends_on if state.plan.has(d) or any(a.id == d for a in added)],
                optional=proposed.optional,
                rationale=proposed.rationale,
                added_in_revision=state.plan.revision + 1,
            )
            state.plan.steps.append(step)
            added.append(step)
        for assumption in update.assumptions:
            state.add_assumption(assumption)
        return added, rejected

    def _reject_reason(self, tool: str) -> str | None:
        if not self.registry.has(tool):
            return "tool is not registered"
        if not self.registry.get(tool).enabled:
            return "tool is disabled"
        if self.allowed_tools is not None and tool not in self.allowed_tools:
            return "tool is not allowed for this agent"
        return None

    def _validate_plan(self, state: AgentState, plan: Plan) -> Plan:
        valid: list[PlanStep] = []
        for step in plan.steps:
            reason = self._reject_reason(step.tool)
            if reason:
                state.record_error("plan_validation", {"kind": "validation", "message": f"{step.tool}: {reason}"})
                continue
            valid.append(step)
        plan.steps = valid
        return plan

    async def _finalize(self, state: AgentState, run_started: float, forced_failure: bool = False) -> None:
        with tracer.start_as_current_span("agent.finalize"):
            try:
                result = await self.finalizer.finalize(state)
            except Exception as exc:  # noqa: BLE001
                state.failure = state.failure or error_payload(exc)
                result = {"outcome": "failed", "status": "failed", "error": str(exc)}
        state.result = result
        state.outcome = result.get("outcome")
        state.active_seconds += self.clock() - run_started
        await self.emit(state, "session_finalized", {"outcome": state.outcome, "summary": result.get("summary")})
        failed = forced_failure or result.get("status") == "failed"
        target = AgentStatus.FAILED if failed else AgentStatus.COMPLETED
        if not can_transition(state.status, target):
            await self.transition(state, AgentStatus.RUNNING, "finalizing")
        await self.transition(state, target, state.outcome or "")
