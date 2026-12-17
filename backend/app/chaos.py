"""Chaos engineering: deterministic fault injection + 10 recovery experiments.

Safety rails:
  * disabled unless CHAOS_ENABLED=true, and never allowed when ENVIRONMENT=production
  * every experiment runs in its own database (<MONGODB_DB>_chaos), seeded fresh and
    dropped afterwards - never against real customer data
  * faults are injected through explicit hooks (tool executor, LLM wrapper) or by pointing a
    single request context at an unreachable MongoDB; nothing global is modified
  * a seed makes retry jitter and fault decisions reproducible
  * each run returns (and stores) a machine-readable result with recovery checks

Run all:  python -m app.chaos            (or POST /api/chaos/experiments/{id}/run)
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import httpx

from app.agent.support_agent import AgentFactory, create_session
from app.config import Settings, get_settings
from app.db import make_client, mongo, utcnow
from app.harness.errors import BusinessRuleError, DependencyError, TransientError, WorkerCrash
from app.harness.llm import RateLimitedError, ResilientLLM
from app.harness.retry import CircuitBreaker, RetryBudget, RetryPolicy
from app.harness.state import AgentStatus, can_transition
from app.security import create_token
from app.services import approvals as approval_service
from app.services import commerce
from app.services.settings import AgentSettings, save_settings
from app.worker import Worker


# ================================================================ fault injection
@dataclass
class Fault:
    kind: str  # error | latency | rate_limit | malformed | crash
    times: int | None = None  # None = every time
    latency_s: float = 0.0
    error: str = "dependency"  # dependency | transient
    payload: str = ""  # for malformed model output
    hits: int = 0


class FaultInjector:
    """Hooks called by the ToolExecutor (``tool``) and ResilientLLM (``llm``)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.faults: dict[str, Fault] = {}
        self.log: list[dict[str, Any]] = []

    def add(self, target: str, fault: Fault) -> None:
        self.faults[target] = fault

    def clear(self) -> None:
        self.faults.clear()

    def _match(self, kind: str, name: str) -> Fault | None:
        fault = self.faults.get(f"{kind}:{name}") or self.faults.get(f"{kind}:*")
        if fault is None or (fault.times is not None and fault.hits >= fault.times):
            return None
        fault.hits += 1
        self.log.append({"target": f"{kind}:{name}", "fault": fault.kind, "at": time.time()})
        return fault

    async def _apply(self, fault: Fault, name: str) -> str | None:
        if fault.kind == "latency":
            await asyncio.sleep(fault.latency_s)
        elif fault.kind == "error":
            cls = TransientError if fault.error == "transient" else DependencyError
            raise cls(f"[chaos] injected {fault.error} failure in {name}")
        elif fault.kind == "rate_limit":
            raise RateLimitedError(f"[chaos] injected HTTP 429 for {name}")
        elif fault.kind == "crash":
            raise WorkerCrash(f"[chaos] worker crashed during {name}")
        elif fault.kind == "malformed":
            return fault.payload
        return None

    async def tool(self, name: str, info: dict[str, Any]) -> None:
        fault = self._match("tool", name)
        if fault:
            await self._apply(fault, name)

    async def llm(self, task: str) -> str | None:
        fault = self._match("llm", task)
        return await self._apply(fault, task) if fault else None


# ================================================================ lab (isolated environment)
@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Lab:
    env: Settings
    seed: int
    suffix: str = "chaos"  # isolated database: <MONGODB_DB>_<suffix>
    checks: list[Check] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.env.environment == "production":
            raise RuntimeError("Lab environments never run in production")
        # Throwaway databases have no Atlas Search index: always use the local cosine adapter here.
        self.env = self.env.model_copy(update={"vector_search_backend": "local"})
        self.client = make_client(self.env.mongodb_uri, self.env.mongodb_timeout_ms)
        self.db_name = f"{self.env.mongodb_db}_{self.suffix}"
        self.db = self.client[self.db_name]
        self.faults = FaultInjector(self.seed)
        self.factory = AgentFactory(self.env, fault_hooks=self.faults, seed=self.seed)
        self.worker = Worker(self.db, self.env, self.factory, worker_id=f"{self.suffix}-worker-{uuid.uuid4().hex[:4]}")

    async def setup(self, **settings: Any) -> None:
        from app.seed import seed

        await seed(self.db, self.factory.llm(AgentSettings()), reset=True)
        if settings:
            await save_settings(self.db, AgentSettings(**settings), expected_version=0, user_id="chaos")

    async def close(self) -> None:
        await self.client.drop_database(self.db_name)
        await self.client.close()

    def step(self, text: str) -> None:
        self.steps.append(text)

    def check(self, name: str, passed: bool, detail: Any = "") -> bool:
        self.checks.append(Check(name, bool(passed), str(detail)[:500]))
        return bool(passed)

    async def ticket(self, customer_ref: str, subject: str) -> dict[str, Any]:
        customer = await self.db.customers.find_one({"customer_ref": customer_ref})
        return await self.db.tickets.find_one({"customer_id": customer["_id"], "subject": subject})

    async def start(self, ticket: dict[str, Any]) -> str:
        settings = await _settings(self.db)
        session, _ = await create_session(self.db, ticket, created_by="chaos", agent_settings=settings,
                                         provider=self.factory.provider_name(settings))
        await self.worker.queue.enqueue("investigate", session["_id"])
        return str(session["_id"])

    async def run_job(self) -> dict[str, Any] | None:
        """Claim and process the next job like the worker loop does."""
        job = await self.worker.queue.claim(self.worker.worker_id)
        if job:
            await self.worker.process(job)
        return job

    async def session(self, sid: str) -> dict[str, Any]:
        from bson import ObjectId

        return await self.db.agent_sessions.find_one({"_id": ObjectId(sid)})

    async def tool_calls(self, sid: str) -> list[dict[str, Any]]:
        from bson import ObjectId

        return await self.db.tool_calls.find({"session_id": ObjectId(sid)}).sort("started_at", 1).to_list(500)

    async def transitions_valid(self, sid: str) -> tuple[bool, str]:
        from bson import ObjectId

        events = await self.db.agent_executions.find({"session_id": ObjectId(sid), "type": "state_transition"}).sort("seq", 1).to_list(500)
        current = AgentStatus.QUEUED
        for e in events:
            src, dst = AgentStatus(e["payload"]["from"]), AgentStatus(e["payload"]["to"])
            if src != current or not can_transition(src, dst):
                return False, f"invalid {src}->{dst} (expected from {current})"
            current = dst
        return True, f"{len(events)} transitions, final {current.value}"

    def api(self, role: str = "admin") -> Callable[[], Awaitable[httpx.AsyncClient]]:
        async def make() -> httpx.AsyncClient:
            from app.main import create_app

            user = await self.db.users.find_one({"role": role})
            app = create_app(self.env)
            app.state.factory = self.factory
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://chaos.local",
                                     headers={"Authorization": f"Bearer {create_token(str(user['_id']), role)}"})
        return make


async def _settings(db) -> AgentSettings:
    from app.services.settings import load_settings

    return await load_settings(db)


# ================================================================ experiments
@dataclass
class Experiment:
    name: str
    hypothesis: str
    run: Callable[[Lab], Awaitable[None]]


async def exp_mongodb_failure(lab: Lab) -> None:
    await lab.setup()
    ticket = await lab.ticket("CUS-1001", "Order hasn't arrived")
    lab.faults.add("tool:check_delivery_status", Fault("crash", times=1))
    sid = await lab.start(ticket)
    try:
        await lab.run_job()
    except WorkerCrash:
        lab.step("worker crashed mid-investigation (session left RUNNING, job leased)")
    lab.faults.clear()
    client = await lab.api()()
    broken = make_client("mongodb://127.0.0.1:1", timeout_ms=300)["unreachable"]
    lab.step("pointing API requests at an unreachable MongoDB")
    with mongo.override(broken):
        r1 = await client.get("/api/tickets")
        r2 = await client.post("/api/tickets", json={"customer_id": str(ticket["customer_id"]), "subject": "During outage", "body": "Created during outage?"})
        live = await client.get("/health/live")
        ready = await client.get("/health/ready")
    lab.check("reads fail safely with 503", r1.status_code == 503 and r1.json()["error"]["code"] == "dependency_unavailable", r1.status_code)
    lab.check("writes return no false success", r2.status_code == 503, r2.status_code)
    lab.check("liveness unaffected", live.status_code == 200)
    lab.check("readiness reports MongoDB down", ready.status_code == 503 and ready.json()["checks"]["mongodb"]["status"] == "down")
    lab.step("restoring MongoDB")
    with mongo.override(lab.db):
        r3 = await client.get("/api/tickets")
        ready2 = await client.get("/health/ready")
    lab.check("API recovers after reconnection", r3.status_code == 200 and ready2.status_code == 200, r3.status_code)
    lab.check("no ticket was created during the outage", await lab.db.tickets.count_documents({"subject": "During outage"}) == 0)
    await lab.db.jobs.update_many({"status": "leased"}, {"$set": {"lease_expires_at": utcnow() - timedelta(seconds=1)}})
    await lab.run_job()
    s = await lab.session(sid)
    lab.check("interrupted investigation recovered and completed", s["status"] == "COMPLETED", s["status"])
    await client.aclose()


async def exp_queue_without_worker(lab: Lab) -> None:
    await lab.setup()
    ticket = await lab.ticket("CUS-1010", "Speaker never arrived")
    client = await lab.api("supervisor")()
    with mongo.override(lab.db):
        r = await client.post(f"/api/tickets/{ticket['_id']}/investigate")
        dup = await client.post(f"/api/tickets/{ticket['_id']}/investigate")
        ready = await client.get("/health/ready")
    lab.check("investigation accepted while no worker runs", r.status_code == 202, r.text[:200])
    lab.check("duplicate request reuses the active session", dup.json().get("session_id") == r.json().get("session_id") and dup.json().get("created") is False)
    lab.check("exactly one job queued (duplicate-task prevention)", await lab.db.jobs.count_documents({"active": True}) == 1)
    lab.check("readiness stays ready and reports missing workers", ready.status_code == 200 and ready.json()["checks"]["workers"]["status"] == "none")
    await asyncio.sleep(1.0)
    s = await lab.session(r.json()["session_id"])
    lab.check("task is not lost while waiting (still QUEUED)", s["status"] == "QUEUED")
    lab.step("starting a worker")
    await lab.run_job()
    s = await lab.session(r.json()["session_id"])
    job = await lab.db.jobs.find_one({"session_id": s["_id"]})
    lab.check("worker processed the queued task", s["status"] in ("COMPLETED", "WAITING_FOR_APPROVAL") and job["status"] == "done", f"{s['status']} / {job['status']}")
    await client.aclose()


async def exp_llm_timeout(lab: Lab) -> None:
    await lab.setup(llm_timeout_s=1, llm_max_attempts=2)
    lab.faults.add("llm:*", Fault("latency", latency_s=1.5))
    ticket = await lab.ticket("CUS-1001", "Order hasn't arrived")
    sid = await lab.start(ticket)
    started = time.perf_counter()
    await lab.run_job()
    elapsed = time.perf_counter() - started
    s = await lab.session(sid)
    llm = lab.factory._llm
    events = await lab.db.agent_executions.find({"session_id": s["_id"], "type": "llm_call"}).to_list(100)
    lab.check("timeouts recorded as transient failures", events and all(not e["payload"]["ok"] for e in events)
              and any(e["payload"]["error_kind"] == "transient" for e in events), [e["payload"]["error_kind"] for e in events])
    lab.check("retry policy bounded attempts", all(e["payload"]["attempts"] <= 2 for e in events))
    lab.check("circuit breaker opened", llm.breaker.times_opened >= 1, llm.breaker.snapshot())
    lab.check("agent degraded to deterministic playbook and completed", s["status"] == "COMPLETED" and s["degraded"], s["status"])
    ok, detail = await lab.transitions_valid(sid)
    lab.check("all state transitions valid", ok, detail)
    lab.check("no tool call left running", not any(c["status"] == "running" for c in await lab.tool_calls(sid)))
    lab.check("finished within bounded time", elapsed < 60, f"{elapsed:.1f}s")


async def exp_llm_rate_limit(lab: Lab) -> None:
    from app.agent.llm_providers import SimulationProvider
    from app.agent.planner import TicketClassification

    lab.faults.add("llm:*", Fault("rate_limit"))
    delays: list[float] = []

    async def record_sleep(d: float) -> None:
        delays.append(d)

    policy = RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=8)
    llm = ResilientLLM(SimulationProvider(), retry_policy=policy, breaker=CircuitBreaker("llm-chaos", failure_threshold=1000),
                       budget=RetryBudget(ratio=0.2, min_tokens=10), rng=random.Random(lab.seed), sleep=record_sleep,
                       fault_hook=lab.faults.llm)
    ctx = {"subject": "x", "body": "where is my order", "tier": "standard"}
    results = await asyncio.gather(*(llm.generate(task="classify", system="", prompt="p", schema=TicketClassification, context=ctx)
                                      for _ in range(20)), return_exceptions=True)
    provider_hits = len(lab.faults.log)
    lab.check("every call fails with a classified 429 (no false success)", all(isinstance(r, RateLimitedError) for r in results))
    lab.check("retry budget prevents a retry storm", provider_hits <= 20 + 10 + 4 and provider_hits < 20 * policy.max_attempts,
              f"{provider_hits} provider calls for 20 requests (unbounded would be {20 * policy.max_attempts})")
    lab.check("backoff applied with jitter within caps", delays and all(0 <= d <= policy.max_delay_s for d in delays) and len(set(delays)) > 1,
              [round(d, 2) for d in delays[:8]])
    lab.faults.clear()
    parsed, _ = await llm.generate(task="classify", system="", prompt="p", schema=TicketClassification, context=ctx)
    lab.check("recovers once the provider stops rate limiting", parsed.category == "order_tracking")


async def exp_worker_crash(lab: Lab) -> None:
    await lab.setup()
    ticket = await lab.ticket("CUS-1001", "Order hasn't arrived")
    lab.faults.add("tool:check_delivery_status", Fault("crash", times=1))
    sid = await lab.start(ticket)
    try:
        await lab.run_job()
        lab.check("crash injected", False, "worker did not crash")
    except WorkerCrash:
        lab.step("worker process died while check_delivery_status was running")
    s = await lab.session(sid)
    lab.check("persisted state survives the crash", s["status"] in ("RUNNING", "PLANNING"), s["status"])
    job = await lab.db.jobs.find_one({"session_id": s["_id"]})
    lab.check("job still leased by the dead worker", job["status"] == "leased")
    lab.step("lease expires; a second worker claims the job")
    await lab.db.jobs.update_one({"_id": job["_id"]}, {"$set": {"lease_expires_at": utcnow() - timedelta(seconds=1)}})
    lab.worker.worker_id = "chaos-worker-2"
    await lab.run_job()
    s = await lab.session(sid)
    calls = await lab.tool_calls(sid)
    events = await lab.db.agent_executions.find({"session_id": s["_id"], "type": "recovery"}).to_list(10)
    lab.check("interrupted execution detected (recovery event)", bool(events), events[0]["payload"] if events else None)
    lab.check("session resumed to completion", s["status"] == "COMPLETED", s["status"])
    by_tool: dict[str, list[str]] = {}
    for c in calls:
        by_tool.setdefault(c["tool"], []).append(c["status"])
    lab.check("completed steps not repeated", by_tool.get("get_order_details") == ["succeeded"] and by_tool.get("classify_ticket") == ["succeeded"], by_tool)
    lab.check("interrupted step re-run safely", by_tool.get("check_delivery_status") == ["interrupted", "succeeded"], by_tool.get("check_delivery_status"))
    job = await lab.db.jobs.find_one({"_id": job["_id"]})
    lab.check("job acknowledged after recovery", job["status"] == "done" and job["attempts"] == 2, f"{job['status']} attempts={job['attempts']}")


async def exp_duplicate_tool_execution(lab: Lab) -> None:
    await lab.setup()
    db = lab.db
    charge = await commerce.get_payment(db, "TXN-30002")
    first = await commerce.initiate_refund(db, charge=charge, amount=50, reason="chaos", idempotency_key="chaos-key-1", approval_id=None, actor="chaos")
    again = await commerce.initiate_refund(db, charge=charge, amount=50, reason="chaos", idempotency_key="chaos-key-1", approval_id=None, actor="chaos")
    lab.check("same idempotency key returns the original refund", again["duplicate"] and again["refund"]["_id"] == first["refund"]["_id"])
    orphan = await commerce.get_payment(db, "TXN-20003")

    async def attempt(i: int) -> Any:
        fresh = await commerce.get_payment(db, "TXN-20003")
        try:
            return await commerce.initiate_refund(db, charge=fresh, amount=orphan["amount"], reason="chaos", idempotency_key=f"chaos-concurrent-{i}", approval_id=None, actor="chaos")
        except BusinessRuleError as exc:
            return exc

    outcomes = await asyncio.gather(*(attempt(i) for i in range(8)))
    successes = [o for o in outcomes if isinstance(o, dict)]
    after = await commerce.get_payment(db, "TXN-20003")
    processed = await db.payments.count_documents({"parent_payment_id": orphan["_id"], "status": "processed"})
    lab.check("8 concurrent full refunds -> exactly one succeeds", len(successes) == 1, f"{len(successes)} succeeded")
    lab.check("refunded amount never exceeds the captured amount", after["refunded_amount"] == orphan["amount"], after["refunded_amount"])
    lab.check("one processed refund record", processed == 1, processed)
    total_first = await db.payments.count_documents({"parent_payment_id": charge["_id"], "status": "processed"})
    lab.check("no duplicate side effects on the first charge", total_first == 1, total_first)


async def exp_slow_tool(lab: Lab) -> None:
    await lab.setup(tool_max_attempts=2, tool_base_delay_s=0)
    lab.faults.add("tool:get_order_details", Fault("latency", latency_s=6))  # tool timeout is 5s
    ticket = await lab.ticket("CUS-1001", "Order hasn't arrived")
    sid = await lab.start(ticket)
    client = await lab.api()()
    started = time.perf_counter()
    job = asyncio.create_task(lab.run_job())
    latencies = []
    while not job.done():
        t0 = time.perf_counter()
        await client.get("/health/live")
        latencies.append(time.perf_counter() - t0)
        await asyncio.sleep(0.5)
    await job
    elapsed = time.perf_counter() - started
    calls = [c for c in await lab.tool_calls(sid) if c["tool"] == "get_order_details"]
    lab.check("timeout enforced on the slow tool", calls and calls[0]["status"] == "failed" and "timed out" in (calls[0]["error"] or ""), calls[0]["error"] if calls else None)
    lab.check("retries limited to the configured attempts", calls and calls[0]["attempts"] == 2, calls[0]["attempts"] if calls else None)
    s = await lab.session(sid)
    lab.check("session ends without unsupported claims", s["status"] == "FAILED" and s["outcome"] == "needs_human", f"{s['status']} {s['outcome']}")
    lab.check("execution time bounded", elapsed < 30, f"{elapsed:.1f}s")
    lab.check("other requests stay responsive", latencies and max(latencies) < 0.5, f"max {max(latencies) * 1000:.0f} ms over {len(latencies)} requests")
    await client.aclose()


async def exp_concurrent_approvals(lab: Lab) -> None:
    await lab.setup()
    ticket = await lab.ticket("CUS-1002", "Refund for headphones")
    sid = await lab.start(ticket)
    await lab.run_job()
    approval = await lab.db.approval_requests.find_one({"session_id": (await lab.session(sid))["_id"], "status": "pending"})
    lab.check("refund paused for approval", approval is not None and approval["tool"] == "initiate_refund")
    from app.security import CurrentUser

    admin = await lab.db.users.find_one({"role": "admin"})
    sup = await lab.db.users.find_one({"role": "supervisor"})
    users = [CurrentUser(str(admin["_id"]), admin["email"], admin["name"], "admin"), CurrentUser(str(sup["_id"]), sup["email"], sup["name"], "supervisor")]
    results = await asyncio.gather(
        approval_service.decide(lab.db, str(approval["_id"]), users[0], approve=True, reason="ok"),
        approval_service.decide(lab.db, str(approval["_id"]), users[1], approve=False, reason="not justified"),
        return_exceptions=True,
    )
    winners = [r for r in results if isinstance(r, dict)]
    conflicts = [r for r in results if isinstance(r, approval_service.ApprovalConflict)]
    lab.check("exactly one decision recorded", len(winners) == 1 and len(conflicts) == 1, [type(r).__name__ for r in results])
    stored = await lab.db.approval_requests.find_one({"_id": approval["_id"]})
    lab.check("stored decision matches the winner", winners and stored["status"] == winners[0]["status"], stored["status"])
    await lab.worker.queue.enqueue("resume", approval["session_id"])
    await lab.run_job()
    refunds = await lab.db.payments.count_documents({"kind": "refund", "customer_id": ticket["customer_id"], "status": "processed"})
    expected = 1 if stored["status"] == "approved" else 0
    lab.check("side effect consistent with the decision", refunds == expected, f"{refunds} refunds, decision {stored['status']}")
    ok, detail = await lab.transitions_valid(sid)
    lab.check("state transitions consistent", ok, detail)


async def exp_invalid_model_output(lab: Lab) -> None:
    await lab.setup()
    rogue = json.dumps({"steps": [
        {"tool": "drop_database", "args_json": "{}", "reason": "cleanup"},
        {"tool": "initiate_refund", "args_json": json.dumps({"transaction_ref": "TXN-30001", "amount": 999, "reason": "because"}), "reason": "refund"},
        {"tool": "create_escalation", "args_json": "{not json", "reason": "bad args"},
    ], "reasoning": "malicious"})
    lab.faults.add("llm:classify", Fault("malformed", payload="Sure! The category is order tracking."))
    lab.faults.add("llm:plan_investigation", Fault("malformed", payload='{"steps": "not-a-list"}'))
    lab.faults.add("llm:decide_actions", Fault("malformed", payload=rogue))
    ticket = await lab.ticket("CUS-1001", "Order hasn't arrived")
    sid = await lab.start(ticket)
    await lab.run_job()
    s = await lab.session(sid)
    calls = await lab.tool_calls(sid)
    tools = [c["tool"] for c in calls]
    errors = s["state"]["errors"]
    t = await lab.db.tickets.find_one({"_id": ticket["_id"]})
    lab.check("non-JSON classification rejected, fallback used", t["classification"]["source"].startswith("heuristic-fallback"), t["classification"]["source"])
    lab.check("schema-invalid plan rejected and recorded", any(e["where"] == "planner.plan_investigation" for e in errors))
    lab.check("unregistered tool never executed", "drop_database" not in tools)
    lab.check("refund without verified eligibility blocked", "initiate_refund" not in tools
              and await lab.db.approval_requests.count_documents({"session_id": s["_id"]}) == 0)
    lab.check("validation failures recorded in state", any(e["where"] == "planner.validation" for e in errors), [e["where"] for e in errors])
    lab.check("session completed in degraded mode", s["status"] == "COMPLETED" and s["degraded"], s["status"])


async def exp_partial_workflow_failure(lab: Lab) -> None:
    await lab.setup()
    lab.faults.add("tool:check_delivery_status", Fault("error", error="dependency"))
    ticket = await lab.ticket("CUS-1001", "Order hasn't arrived")
    sid = await lab.start(ticket)
    await lab.run_job()
    s = await lab.session(sid)
    report = await lab.db.resolution_reports.find_one({"session_id": s["_id"]})
    body = (report.get("response") or {}).get("body", "")
    lab.check("failure surfaced as needs_human", s["outcome"] == "needs_human", s["outcome"])
    lab.check("no unsupported delivery claims in the reply", "days late" not in body and "latest carrier update" not in body.lower(), body[:200])
    lab.faults.clear()
    lab.step("dependency restored; operator retries the session")
    lab.check("incomplete investigation marked FAILED (retryable)", s["status"] == "FAILED", s["status"])
    runtime = lab.factory.build(lab.db, await _settings(lab.db))
    await runtime.request_retry(sid)
    await lab.worker.queue.enqueue("retry", s["_id"])
    await lab.run_job()
    s = await lab.session(sid)
    calls = await lab.tool_calls(sid)
    count = {t: sum(1 for c in calls if c["tool"] == t) for t in ("get_order_details", "classify_ticket", "check_delivery_status")}
    lab.check("completed steps not repeated", count["get_order_details"] == 1 and count["classify_ticket"] == 1, count)
    lab.check("failed step retried successfully", any(c["tool"] == "check_delivery_status" and c["status"] == "succeeded" for c in calls))
    report = await lab.db.resolution_reports.find_one({"session_id": s["_id"]})
    lab.check("final resolution now verified", s["status"] == "COMPLETED" and s["outcome"] == "resolved", f"{s['status']} {s['outcome']}")
    lab.check("new reply is grounded in the recovered data", "ORD-10001" in report["response"]["body"] and report["response"]["grounded"])


EXPERIMENTS: dict[str, Experiment] = {
    "mongodb-failure": Experiment("MongoDB failure", "Requests fail safely (503, no false success); the API and interrupted work recover after reconnection.", exp_mongodb_failure),
    "queue-without-worker": Experiment("Queue without workers", "With no worker, tasks are durably queued, not lost or duplicated, and processed when a worker returns.", exp_queue_without_worker),
    "llm-timeout": Experiment("Gemini timeout", "Slow LLM responses hit the timeout, retries are bounded, the circuit opens and the agent degrades without inconsistent state.", exp_llm_timeout),
    "llm-rate-limit": Experiment("Gemini rate limiting", "HTTP 429s trigger jittered backoff within a retry budget, so there is no retry storm.", exp_llm_rate_limit),
    "worker-crash": Experiment("Worker crash", "A worker dying mid-investigation is detected via lease expiry; another worker resumes from persisted state without repeating completed steps.", exp_worker_crash),
    "duplicate-tool-execution": Experiment("Duplicate tool execution", "Idempotency keys and atomic guards make refunds exactly-once, even under concurrency.", exp_duplicate_tool_execution),
    "slow-tool": Experiment("Slow tool", "Tool timeouts and attempt limits bound execution while other requests stay responsive.", exp_slow_tool),
    "concurrent-approvals": Experiment("Concurrent approvals", "Two approvers racing on one request record exactly one decision; side effects match it.", exp_concurrent_approvals),
    "invalid-model-output": Experiment("Invalid model output", "Malformed or malicious model output is rejected by schema/registry validation; nothing unsafe runs.", exp_invalid_model_output),
    "partial-workflow-failure": Experiment("Partial workflow failure", "A failing mid-workflow tool yields no unsupported resolution; a retry re-runs only what failed.", exp_partial_workflow_failure),
}


_lock = asyncio.Lock()  # experiments share one isolated database: run them one at a time


async def run_experiment(experiment_id: str, env: Settings | None = None, *, seed: int = 7, triggered_by: str = "cli",
                         store: bool = True) -> dict[str, Any]:
    env = env or get_settings()
    if not env.chaos_allowed:
        raise RuntimeError("Chaos experiments are disabled (CHAOS_ENABLED=true and a non-production ENVIRONMENT required)")
    exp = EXPERIMENTS[experiment_id]
    async with _lock:
        lab = Lab(env, seed)
        started = time.time()
        error = None
        try:
            await exp.run(lab)
        except Exception as exc:  # noqa: BLE001 - an experiment crash is a failed experiment
            error = f"{type(exc).__name__}: {exc}"
            lab.check("experiment ran to completion", False, error)
        finally:
            await lab.close()
    result = {
        "experiment_id": experiment_id,
        "name": exp.name,
        "hypothesis": exp.hypothesis,
        "seed": seed,
        "started_at": utcnow().isoformat(),
        "duration_ms": round((time.time() - started) * 1000),
        "steps": lab.steps,
        "checks": [c.__dict__ for c in lab.checks],
        "passed": bool(lab.checks) and all(c.passed for c in lab.checks),
        "recovery_verified": any(("recover" in c.name or "resum" in c.name) and c.passed for c in lab.checks),
        "isolated_database": lab.db_name,
        "faults_injected": len(lab.faults.log),
        "triggered_by": triggered_by,
        "error": error,
    }
    if store:
        client = make_client(env.mongodb_uri, env.mongodb_timeout_ms)
        try:
            await client[env.mongodb_db].chaos_results.insert_one({**result, "created_at": utcnow()})
        finally:
            await client.close()
    return result


async def main() -> None:
    env = get_settings()
    ids = sys.argv[1:] or list(EXPERIMENTS)
    failed = 0
    for exp_id in ids:
        result = await run_experiment(exp_id, env)
        failed += not result["passed"]
        print(f"{'PASS' if result['passed'] else 'FAIL'}  {exp_id:26} {result['duration_ms']:>6} ms")
        for c in result["checks"]:
            print(f"      [{'x' if c['passed'] else ' '}] {c['name']}" + ("" if c["passed"] else f"  -> {c['detail']}"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
