"""Runtime + executor tests using a toy domain and the in-memory store.

These prove the harness works independently of SupportFlow's customer-support domain.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import pytest
from pydantic import BaseModel

from app.harness.errors import NotFoundError, TransientError, WorkerCrash
from app.harness.executor import ToolExecutor
from app.harness.permissions import (
    Actor,
    ActorKind,
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalStatus,
    ToolPermissionPolicy,
)
from app.harness.registry import (
    Fact,
    Idempotency,
    PermissionLevel,
    RiskLevel,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from app.harness.retry import RetryPolicy
from app.harness.runtime import AgentRuntime
from app.harness.state import (
    AgentState,
    AgentStatus,
    ExecutionLimits,
    Plan,
    PlanStep,
    PlanUpdate,
    ProposedStep,
    StepStatus,
)
from app.harness.store import InMemoryStateStore


class LookupArgs(BaseModel):
    key: str


class TransferArgs(BaseModel):
    amount: int


class World:
    def __init__(self) -> None:
        self.data = {"a": 1, "b": 2}
        self.transfers: list[int] = []
        self.flaky_failures = 0
        self.lookups = 0


def build_registry(world: World, slow: float = 0.0) -> ToolRegistry:
    reg = ToolRegistry()

    async def lookup(args: LookupArgs, ctx) -> ToolResult:
        world.lookups += 1
        if slow:
            await asyncio.sleep(slow)
        if world.flaky_failures > 0:
            world.flaky_failures -= 1
            raise TransientError("temporary glitch")
        if args.key not in world.data:
            raise NotFoundError(f"key {args.key} not found")
        return ToolResult(data={"value": world.data[args.key]}, facts=[Fact(key=f"value_{args.key}", value=world.data[args.key])])

    async def transfer(args: TransferArgs, ctx) -> ToolResult:
        world.transfers.append(args.amount)
        return ToolResult(data={"transferred": args.amount}, verified=True)

    async def verify_transfer(args: TransferArgs, ctx) -> ToolResult | None:
        if args.amount in world.transfers:
            return ToolResult(data={"transferred": args.amount}, verified=True, summary="transfer found")
        return None

    reg.register(ToolSpec(name="lookup", description="read", input_model=LookupArgs, handler=lookup,
                          timeout_s=0.5, retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0)))
    reg.register(ToolSpec(name="transfer", description="money", input_model=TransferArgs, handler=transfer,
                          permission=PermissionLevel.SENSITIVE, risk=RiskLevel.HIGH,
                          idempotency=Idempotency.KEY_REQUIRED, requires_approval=True, verifier=verify_transfer))
    return reg


class ScriptedPlanner:
    def __init__(self, steps: list[PlanStep], followups: list[list[ProposedStep]] | None = None):
        self.steps = steps
        self.followups = list(followups or [])
        self.triggers: list[str] = []

    async def initial_plan(self, state):
        return Plan(goal="test", steps=[s.model_copy() for s in self.steps])

    async def replan(self, state, trigger):
        self.triggers.append(trigger)
        if self.followups and not state.plan.pending():
            return PlanUpdate(add_steps=self.followups.pop(0))
        return PlanUpdate(complete=not state.plan.pending())


class SimpleFinalizer:
    async def finalize(self, state):
        ok = all(s.status == StepStatus.SUCCEEDED for s in state.plan.steps)
        return {"outcome": "resolved" if ok else "partial", "summary": "done"}


class MemoryGate:
    def __init__(self) -> None:
        self.requests: dict[str, dict[str, Any]] = {}
        self.decisions: dict[str, ApprovalStatus] = {}

    async def request(self, *, session_id, step_id, tool_call_id, spec, args, requirement, state_view):
        aid = f"ap{len(self.requests) + 1}"
        self.requests[aid] = {"tool": spec.name, "args": args}
        self.decisions[aid] = ApprovalStatus.PENDING
        return aid

    async def get_decision(self, approval_id):
        return ApprovalDecision(approval_id, self.decisions[approval_id], "human-1", "ok")

    async def mark_executed(self, approval_id, tool_call_id, ok):
        return None


AGENT = Actor(id="agent", kind=ActorKind.AGENT, roles=frozenset({"ai_agent"}))
POLICY = ToolPermissionPolicy(role_levels={"ai_agent": {PermissionLevel.READ, PermissionLevel.WRITE, PermissionLevel.SENSITIVE}})


def make_runtime(world, planner, *, store=None, gate=None, fault_hook=None, slow=0.0, policy=POLICY):
    store = store or InMemoryStateStore()
    reg = build_registry(world, slow=slow)
    gate = gate or MemoryGate()

    async def no_sleep(_):
        return None

    executor = ToolExecutor(reg, store, actor=AGENT, permission_policy=policy, approval_policy=ApprovalPolicy(),
                            approval_gate=gate, rng=random.Random(0), sleep=no_sleep, fault_hook=fault_hook)
    runtime = AgentRuntime(planner=planner, executor=executor, finalizer=SimpleFinalizer(), store=store, registry=reg)
    return runtime, store, gate


async def new_session(store, limits=None) -> str:
    state = AgentState(session_id="sess1", agent="toy", limits=limits or ExecutionLimits())
    await store.save_state(state)
    return state.session_id


async def test_full_lifecycle_with_parallel_reads_and_replanning():
    world = World()
    planner = ScriptedPlanner(
        [PlanStep(id="s1", description="a", tool="lookup", args={"key": "a"}),
         PlanStep(id="s2", description="b", tool="lookup", args={"key": "b"})],
        followups=[[ProposedStep(id="s3", description="dep", tool="lookup", bindings={"key": "s1.missing"}, depends_on=["s1"])]],
    )
    runtime, store, _ = make_runtime(world, planner)
    sid = await new_session(store)
    state = await runtime.run(sid)
    assert state.status == AgentStatus.COMPLETED
    assert state.fact("value_a") == 1 and state.fact("value_b") == 2
    # binding to a value that was never retrieved blocks the step instead of guessing
    assert state.plan.get("s3").status == StepStatus.BLOCKED
    transitions = [e["payload"]["to"] for e in store.events if e["type"] == "state_transition"]
    assert transitions[0] == "PLANNING" and transitions[-1] == "COMPLETED"
    assert "plan_updated" in store.event_types()


async def test_transient_failure_is_retried_and_counted():
    world = World()
    world.flaky_failures = 2
    runtime, store, _ = make_runtime(world, ScriptedPlanner([PlanStep(id="s1", description="a", tool="lookup", args={"key": "a"})]))
    state = await runtime.run(await new_session(store))
    assert state.status == AgentStatus.COMPLETED
    call = (await store.list_tool_calls(state.session_id))[0]
    assert call.status == "succeeded" and call.attempts == 3
    assert "tool_retry" in store.event_types()


async def test_permanent_failure_is_not_retried():
    world = World()
    runtime, store, _ = make_runtime(world, ScriptedPlanner([PlanStep(id="s1", description="a", tool="lookup", args={"key": "zzz"})]))
    state = await runtime.run(await new_session(store))
    assert world.lookups == 1
    assert state.plan.get("s1").status == StepStatus.FAILED
    assert state.plan.get("s1").error_kind == "permanent"


async def test_invalid_arguments_and_unknown_tools_never_execute():
    world = World()
    planner = ScriptedPlanner([PlanStep(id="s1", description="bad", tool="lookup", args={"key": 5, "extra": 1}),
                               PlanStep(id="s2", description="rogue", tool="drop_database")])
    runtime, store, _ = make_runtime(world, planner)
    state = await runtime.run(await new_session(store))
    assert world.lookups == 0
    assert state.plan.get("s1").error_kind == "validation"
    assert not state.plan.has("s2")  # unregistered tool removed during plan validation


async def test_permission_denied_for_actor_without_role():
    world = World()
    policy = ToolPermissionPolicy(role_levels={"ai_agent": {PermissionLevel.READ}})
    planner = ScriptedPlanner([PlanStep(id="s1", description="pay", tool="transfer", args={"amount": 5})])
    runtime, store, _ = make_runtime(world, planner, policy=policy)
    state = await runtime.run(await new_session(store))
    assert world.transfers == []
    assert state.plan.get("s1").error_kind == "authorization"


async def test_timeout_is_enforced():
    world = World()
    runtime, store, _ = make_runtime(world, ScriptedPlanner([PlanStep(id="s1", description="a", tool="lookup", args={"key": "a"})]), slow=2.0)
    state = await runtime.run(await new_session(store))
    step = state.plan.get("s1")
    assert step.status == StepStatus.FAILED and "timed out" in step.error
    assert step.error_kind == "transient"


async def test_approval_pauses_and_resumes_exactly_once():
    world = World()
    planner = ScriptedPlanner([PlanStep(id="s1", description="pay", tool="transfer", args={"amount": 10})])
    runtime, store, gate = make_runtime(world, planner)
    sid = await new_session(store)
    state = await runtime.run(sid)
    assert state.status == AgentStatus.WAITING_FOR_APPROVAL
    assert world.transfers == []
    # still pending -> running again changes nothing
    state = await runtime.run(sid)
    assert state.status == AgentStatus.WAITING_FOR_APPROVAL
    gate.decisions["ap1"] = ApprovalStatus.APPROVED
    state = await runtime.run(sid)
    assert state.status == AgentStatus.COMPLETED
    assert world.transfers == [10]
    # re-running a completed session has no side effects
    await runtime.run(sid)
    assert world.transfers == [10]


async def test_rejected_approval_never_executes():
    world = World()
    planner = ScriptedPlanner([PlanStep(id="s1", description="pay", tool="transfer", args={"amount": 10})])
    runtime, store, gate = make_runtime(world, planner)
    sid = await new_session(store)
    await runtime.run(sid)
    gate.decisions["ap1"] = ApprovalStatus.REJECTED
    state = await runtime.run(sid)
    assert world.transfers == []
    assert state.plan.get("s1").status == StepStatus.REJECTED
    assert state.status == AgentStatus.COMPLETED and state.outcome == "partial"


async def test_duplicate_side_effects_are_blocked_within_session():
    world = World()
    gate = MemoryGate()
    planner = ScriptedPlanner([
        PlanStep(id="s1", description="pay", tool="transfer", args={"amount": 7}),
        PlanStep(id="s2", description="pay again", tool="transfer", args={"amount": 7}, depends_on=["s1"]),
    ])
    runtime, store, gate = make_runtime(world, planner, gate=gate)
    sid = await new_session(store)
    await runtime.run(sid)
    gate.decisions["ap1"] = ApprovalStatus.APPROVED
    state = await runtime.run(sid)
    assert world.transfers == [7]
    assert state.plan.get("s2").status == StepStatus.SUCCEEDED
    statuses = {c.step_id: c.status for c in await store.list_tool_calls(sid) if c.status != "awaiting_approval"}
    assert statuses["s2"] == "duplicate"


async def test_iteration_limit_fails_session():
    world = World()
    steps = [PlanStep(id=f"s{i}", description="x", tool="lookup", args={"key": "a"}, depends_on=[f"s{i-1}"] if i > 1 else []) for i in range(1, 6)]
    runtime, store, _ = make_runtime(world, ScriptedPlanner(steps))
    sid = await new_session(store, ExecutionLimits(max_iterations=2))
    state = await runtime.run(sid)
    assert state.status == AgentStatus.FAILED
    assert "Iteration limit" in state.failure["message"]


async def test_crash_recovery_resumes_without_repeating_completed_steps():
    world = World()
    crashed = {"done": False}

    async def crash_once(tool, info):
        if info["step_id"] == "s2" and not crashed["done"]:
            crashed["done"] = True
            raise WorkerCrash()

    planner = ScriptedPlanner([
        PlanStep(id="s1", description="a", tool="lookup", args={"key": "a"}),
        PlanStep(id="s2", description="b", tool="lookup", args={"key": "b"}, depends_on=["s1"]),
    ])
    runtime, store, _ = make_runtime(world, planner, fault_hook=crash_once)
    sid = await new_session(store)
    with pytest.raises(WorkerCrash):
        await runtime.run(sid)
    persisted = await store.load_state(sid)
    assert persisted.status == AgentStatus.RUNNING  # nothing cleaned up, like a real crash
    lookups_before = world.lookups
    state = await runtime.run(sid)  # another worker picks it up
    assert state.status == AgentStatus.COMPLETED
    assert world.lookups == lookups_before + 1  # only s2 re-ran
    assert "recovery" in store.event_types()
    s1_calls = [c for c in await store.list_tool_calls(sid) if c.step_id == "s1"]
    assert len(s1_calls) == 1


async def test_crash_during_side_effect_is_verified_not_repeated():
    world = World()
    gate = MemoryGate()

    async def crash_after_transfer(tool, info):
        return None

    planner = ScriptedPlanner([PlanStep(id="s1", description="pay", tool="transfer", args={"amount": 3})])
    runtime, store, gate = make_runtime(world, planner, gate=gate)
    sid = await new_session(store)
    await runtime.run(sid)
    gate.decisions["ap1"] = ApprovalStatus.APPROVED

    # Simulate: the transfer happened, then the worker died before recording success.
    original = runtime.registry.get("transfer").handler

    async def transfer_then_crash(args, ctx):
        await original(args, ctx)
        raise WorkerCrash()

    runtime.registry.get("transfer").handler = transfer_then_crash
    with pytest.raises(WorkerCrash):
        await runtime.run(sid)
    runtime.registry.get("transfer").handler = original
    state = await runtime.run(sid)
    assert world.transfers == [3]  # verifier found it; not repeated
    assert state.plan.get("s1").status == StepStatus.SUCCEEDED
    assert state.status == AgentStatus.COMPLETED


async def test_operator_retry_keeps_completed_steps():
    world = World()
    planner = ScriptedPlanner([
        PlanStep(id="s1", description="a", tool="lookup", args={"key": "a"}),
        PlanStep(id="s2", description="c", tool="lookup", args={"key": "c"}, depends_on=["s1"]),
    ])
    runtime, store, _ = make_runtime(world, planner)
    sid = await new_session(store)
    state = await runtime.run(sid)
    assert state.plan.get("s2").status == StepStatus.FAILED
    # fix the world, then retry: s1 must not run again
    world.data["c"] = 3
    # force a failed status to exercise the operator retry path
    state.status = AgentStatus.FAILED
    store.states[sid]["status"] = "FAILED"
    lookups = world.lookups
    await runtime.request_retry(sid)
    state = await runtime.run(sid)
    assert state.status == AgentStatus.COMPLETED
    assert world.lookups == lookups + 1
    assert state.fact("value_c") == 3
