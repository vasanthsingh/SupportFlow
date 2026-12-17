"""Wires the generic harness into the SupportFlow customer-support agent.

    MongoStateStore     harness StateStore on MongoDB (optimistic concurrency on sessions)
    approval_policy()   SupportFlow's approval rules (independent of the model)
    SupportFinalizer    builds the resolution report and closes out the ticket
    AgentFactory        builds a ready-to-run AgentRuntime from current settings
    start_investigation creates a QUEUED session + a durable job for the worker
"""

from __future__ import annotations

import random
from typing import Any

from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase

from app.agent.llm_providers import GeminiProvider, SimulationProvider
from app.agent.planner import SupportPlanner, View
from app.config import Settings
from app.db import utcnow
from app.harness.errors import ConcurrencyError, NotFoundError
from app.harness.executor import ToolExecutor
from app.harness.llm import ResilientLLM
from app.harness.permissions import (
    Actor,
    ActorKind,
    ApprovalDecisionRequirement,
    ApprovalPolicy,
    ToolPermissionPolicy,
)
from app.harness.registry import PermissionLevel, RiskLevel, ToolRegistry, ToolSpec
from app.harness.retry import CircuitBreaker, RetryPolicy
from app.harness.runtime import AgentRuntime
from app.harness.state import AgentState, AgentStatus, StepStatus, is_terminal
from app.harness.store import ToolCallRecord
from app.security import redact
from app.services.approvals import MongoApprovalGate
from app.services.knowledge import AtlasVectorSearch, KnowledgeService, LocalVectorSearch
from app.services.settings import AgentSettings
from app.tools import Services

AGENT_NAME = "supportflow-support-agent"
AGENT_ACTOR = Actor(id="supportflow-ai", kind=ActorKind.AGENT, roles=frozenset({"ai_agent"}), display_name="SupportFlow AI")
# The AI agent may *request* sensitive tools; the approval gate decides whether they run.
AGENT_PERMISSIONS = {"ai_agent": {PermissionLevel.READ, PermissionLevel.WRITE, PermissionLevel.SENSITIVE}}
SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


# ================================================================ state store
class MongoStateStore:
    def __init__(self, db: AsyncDatabase) -> None:
        self.db = db

    async def save_state(self, state: AgentState) -> None:
        doc = state.model_dump(mode="json")
        result = await self.db.agent_sessions.update_one(
            {"_id": ObjectId(state.session_id), "version": state.version},
            {"$set": {
                "state": doc, "status": state.status.value, "version": state.version + 1, "updated_at": utcnow(),
                "outcome": state.outcome, "degraded": state.degraded,
                "metrics": {"tool_calls": state.tool_calls, "iterations": state.iteration, "retries": state.retries,
                            "replans": state.replans, "active_seconds": round(state.active_seconds, 3), **state.usage.model_dump()},
                **({"finished_at": utcnow()} if is_terminal(state.status) else {}),
            }},
        )
        if result.matched_count == 0:
            raise ConcurrencyError(f"Session {state.session_id} was modified concurrently (version {state.version})")
        state.version += 1

    async def load_state(self, session_id: str) -> AgentState:
        doc = await self.db.agent_sessions.find_one({"_id": ObjectId(session_id)})
        if not doc:
            raise NotFoundError(f"Session {session_id} not found")
        state = AgentState.model_validate(doc["state"])
        state.version = doc["version"]
        return state

    async def record_event(self, session_id: str, event_type: str, payload: dict[str, Any]) -> None:
        # The sequence number comes from an atomic $inc on the session, giving a gap-free,
        # ordered event stream that SSE clients can resume from (Last-Event-ID).
        session = await self.db.agent_sessions.find_one_and_update(
            {"_id": ObjectId(session_id)}, {"$inc": {"event_seq": 1}},
            projection={"event_seq": 1, "ticket_id": 1}, return_document=ReturnDocument.AFTER,
        )
        await self.db.agent_executions.insert_one({
            "session_id": ObjectId(session_id), "ticket_id": session["ticket_id"], "seq": session["event_seq"],
            "type": event_type, "payload": redact(payload), "created_at": utcnow(),
        })

    async def save_tool_call(self, record: ToolCallRecord) -> None:
        doc = record.model_dump(mode="json")
        doc["args"] = redact(doc["args"])
        doc.pop("id")
        session = await self.db.agent_sessions.find_one({"_id": ObjectId(record.session_id)}, {"ticket_id": 1})
        doc["session_id"] = ObjectId(record.session_id)
        doc["ticket_id"] = session["ticket_id"] if session else None
        await self.db.tool_calls.update_one({"_id": record.id}, {"$set": doc}, upsert=True)

    async def list_tool_calls(self, session_id: str) -> list[ToolCallRecord]:
        docs = await self.db.tool_calls.find({"session_id": ObjectId(session_id)}).sort("started_at", 1).to_list(1000)
        return [ToolCallRecord.model_validate({**d, "id": d["_id"], "session_id": str(d["session_id"])}) for d in docs]

    async def get_idempotent_result(self, key: str) -> dict[str, Any] | None:
        doc = await self.db.idempotency_records.find_one({"key": key})
        return doc["result"] if doc else None

    async def save_idempotent_result(self, key: str, result: dict[str, Any]) -> None:
        await self.db.idempotency_records.update_one(
            {"key": key}, {"$setOnInsert": {"key": key, "result": result, "created_at": utcnow()}}, upsert=True
        )

    async def cancel_requested(self, session_id: str) -> bool:
        doc = await self.db.agent_sessions.find_one({"_id": ObjectId(session_id)}, {"cancel_requested": 1})
        return bool(doc and doc.get("cancel_requested"))


# ================================================================ approval rules
def approval_policy(settings: AgentSettings) -> ApprovalPolicy:
    def sensitive_response(spec: ToolSpec, args: Any, view: dict[str, Any]) -> ApprovalDecisionRequirement | None:
        if spec.name != "send_customer_response":
            return None
        mode = settings.response_approval_mode
        if mode == "never":
            return None
        if mode == "always":
            return ApprovalDecisionRequirement(True, "All customer replies require review (settings)", RiskLevel.MEDIUM)
        results = view.get("results", {}).values()
        cls = next((r["classification"] for r in results if isinstance(r, dict) and "classification" in r), {})
        response = next((r["response"] for r in results if isinstance(r, dict) and "response" in r), {})
        reasons = []
        if cls.get("priority") in ("critical", "high"):
            reasons.append(f"{cls['priority']} priority ticket")
        if cls.get("sentiment") == "very_negative":
            reasons.append("very negative sentiment")
        if cls.get("injection_suspected"):
            reasons.append("possible prompt injection in the ticket")
        if not response.get("grounded", True):
            reasons.append("draft did not pass the grounding check")
        if any(w in response.get("body", "").lower() for w in ("legal", "compensation", "lawyer")):
            reasons.append("legal/compensation wording")
        if reasons:
            return ApprovalDecisionRequirement(True, "Sensitive reply: " + ", ".join(reasons), RiskLevel.MEDIUM)
        return None

    def high_severity_escalation(spec: ToolSpec, args: Any, view: dict[str, Any]) -> ApprovalDecisionRequirement | None:
        if spec.name != "create_escalation" or settings.escalation_approval_severity == "never":
            return None
        if SEVERITY_RANK[args.severity] >= SEVERITY_RANK[settings.escalation_approval_severity]:
            return ApprovalDecisionRequirement(True, f"{args.severity} escalation requires supervisor approval", RiskLevel.HIGH)
        return None

    overrides = {name: o.requires_approval for name, o in settings.tool_overrides.items() if o.requires_approval is not None}
    return ApprovalPolicy(overrides=overrides, rules=[sensitive_response, high_severity_escalation])


# ================================================================ finalizer
class SupportFinalizer:
    def __init__(self, db: AsyncDatabase) -> None:
        self.db = db

    async def finalize(self, state: AgentState) -> dict[str, Any]:
        v = View(state)
        ticket_id = ObjectId(state.scope["ticket_id"])
        plan = state.plan
        response = (v.latest("generate_response") or {}).get("response")
        sent = bool(v.latest("send_customer_response"))
        refunds = [r["refund"] for r in v.results("initiate_refund")]
        escalation = (v.latest("create_escalation") or {}).get("escalation")
        rejected = [s for s in plan.steps if s.status == StepStatus.REJECTED] if plan else []
        failed = [s for s in plan.steps if s.status in (StepStatus.FAILED, StepStatus.BLOCKED)] if plan else []

        if state.failure:
            outcome = "failed"
        elif response and response["resolution_type"] == "investigation_incomplete":
            outcome = "needs_human"
        elif escalation:
            outcome = "escalated"
        elif response and response["ticket_status"] == "pending_customer" and sent:
            outcome = "awaiting_customer"
        elif sent:
            outcome = "resolved"
        elif response:
            outcome = "draft_ready"  # reply exists but was not sent (e.g. rejected at review)
        else:
            outcome = "needs_human"

        actions = []
        for step in plan.steps if plan else []:
            if step.tool in ("initiate_refund", "cancel_order", "update_customer_details", "create_escalation", "send_customer_response") \
                    and step.status in (StepStatus.SUCCEEDED, StepStatus.REJECTED, StepStatus.FAILED):
                actions.append({"step_id": step.id, "tool": step.tool, "status": step.status.value, "args": step.args,
                                "approval_id": step.approval_id, "summary": step.result_summary, "error": step.error})
        cls = v.classification
        report = {
            "session_id": ObjectId(state.session_id),
            "ticket_id": ticket_id,
            "outcome": outcome,
            "summary": self._summary(outcome, response, refunds, escalation, rejected, failed),
            "classification": cls.model_dump(mode="json") if cls else None,
            "verified_facts": [f.model_dump() for f in state.facts if not f.key.startswith("kb[")],
            "assumptions": state.assumptions,
            "evidence": [
                {"title": h["title"], "policy_code": h.get("policy_code"), "score": h["score"], "text": h["text"][:400], "document_id": h["document_id"]}
                for r in v.results("search_knowledge_base") for h in r["results"]
            ] + [
                {"title": r["policy"]["title"], "policy_code": r["policy"]["policy_code"], "score": 1.0,
                 "text": r["policy"]["content"][:400], "document_id": r["policy"]["document_id"]}
                for r in v.results("retrieve_company_policy")
            ],
            "recommendation": next((s.rationale for s in plan.steps if s.tool in ("initiate_refund", "create_escalation", "cancel_order")), None) if plan else None,
            "actions": actions,
            "response": response,
            "response_sent": sent,
            "failed_steps": [{"step_id": s.id, "tool": s.tool, "error": s.error, "error_kind": s.error_kind} for s in failed],
            "degraded": state.degraded,
            "degraded_reasons": state.degraded_reasons,
            "metrics": {"tool_calls": state.tool_calls, "iterations": state.iteration, "replans": state.replans,
                        "retries": state.retries, **state.usage.model_dump()},
            "created_at": utcnow(),
        }
        await self.db.resolution_reports.replace_one({"session_id": report["session_id"]}, report, upsert=True)

        ticket_update: dict[str, Any] = {"latest_outcome": outcome, "resolution_summary": report["summary"], "updated_at": utcnow()}
        ticket = await self.db.tickets.find_one({"_id": ticket_id}, {"status": 1})
        if ticket and ticket["status"] in ("investigating", "waiting_approval"):
            # update_ticket_status did not run (e.g. reply rejected): hand back to humans.
            ticket_update["status"] = "escalated" if escalation else "open"
        if outcome in ("resolved", "awaiting_customer"):
            ticket_update["resolved_by"] = "ai"  # used for the automation-rate metric
        await self.db.tickets.update_one({"_id": ticket_id}, {"$set": ticket_update})
        # An essential investigation step failed: the customer got a holding reply, but the
        # session itself did not succeed. FAILED makes it visible and allows a safe retry.
        incomplete = outcome == "needs_human" and bool(failed) and response is not None \
            and response["resolution_type"] == "investigation_incomplete"
        if incomplete and not state.failure:
            state.failure = {"kind": "dependency", "type": "InvestigationIncomplete",
                             "message": "Essential steps failed: " + ", ".join(f"{s.tool} ({s.error_kind})" for s in failed)}
        return {"outcome": outcome, "summary": report["summary"], "response_sent": sent,
                "refunds": [r["transaction_ref"] for r in refunds],
                "status": "failed" if outcome == "failed" or incomplete else "ok"}

    @staticmethod
    def _summary(outcome, response, refunds, escalation, rejected, failed) -> str:
        parts = [f"Outcome: {outcome}."]
        if response:
            parts.append(f"Resolution: {response['resolution_type']}.")
        for r in refunds:
            parts.append(f"Refund {r['transaction_ref']} {r['status']} ({r['amount']:.2f}, simulated gateway).")
        if escalation:
            parts.append(f"Escalated to {escalation['team']} ({escalation['severity']}).")
        if rejected:
            parts.append(f"Rejected by reviewer: {', '.join(s.tool for s in rejected)}.")
        if failed:
            parts.append(f"Failed steps: {', '.join(s.tool for s in failed)}.")
        return " ".join(parts)


# ================================================================ factory
class AgentFactory:
    """Builds runtimes. Long-lived pieces (LLM client, circuit breakers) are reused across
    sessions in a process so breaker state reflects real dependency health."""

    def __init__(self, env: Settings, fault_hooks: Any = None, seed: int | None = None) -> None:
        self.env = env
        self.fault_hooks = fault_hooks
        self.seed = seed  # fixed seed -> reproducible retry jitter (chaos experiments)
        self._llm: ResilientLLM | None = None
        self._llm_key: tuple | None = None
        self.tool_breakers: dict[str, CircuitBreaker] = {}

    def provider_name(self, agent_settings: AgentSettings) -> str:
        choice = agent_settings.llm_provider if agent_settings.llm_provider != "auto" else self.env.resolved_llm_provider
        if choice == "gemini" and not self.env.gemini_api_key.get_secret_value():
            return "simulation"  # cannot use Gemini without a key; never pretend otherwise
        return choice

    def llm(self, agent_settings: AgentSettings) -> ResilientLLM:
        provider = self.provider_name(agent_settings)
        model = agent_settings.gemini_model or self.env.gemini_model
        key = (provider, model, agent_settings.llm_timeout_s, agent_settings.llm_max_attempts)
        if self._llm is None or self._llm_key != key:
            if provider == "gemini":
                prov: Any = GeminiProvider(self.env.gemini_api_key.get_secret_value(), model,
                                           self.env.gemini_embedding_model, self.env.gemini_embedding_dimensions)
            else:
                prov = SimulationProvider()
            self._llm = ResilientLLM(
                prov, timeout_s=agent_settings.llm_timeout_s,
                retry_policy=RetryPolicy(max_attempts=agent_settings.llm_max_attempts, base_delay_s=0.5, max_delay_s=8),
                breaker=CircuitBreaker("llm", failure_threshold=5, recovery_timeout_s=30),
                fault_hook=self.fault_hooks.llm if self.fault_hooks else None,
                rng=random.Random(self.seed) if self.seed is not None else None,
            )
            self._llm_key = key
        return self._llm

    def knowledge(self, db: AsyncDatabase, agent_settings: AgentSettings) -> KnowledgeService:
        backend: Any = AtlasVectorSearch(self.env.atlas_vector_index) if self.env.vector_search_backend == "atlas" else LocalVectorSearch()
        return KnowledgeService(db, self.llm(agent_settings), backend)

    def registry(self, agent_settings: AgentSettings) -> ToolRegistry:
        registry = ToolRegistry()
        registry.discover("app.tools", agent_settings)
        for name, override in agent_settings.tool_overrides.items():
            if registry.has(name):
                registry.get(name).enabled = override.enabled
        return registry

    def build(self, db: AsyncDatabase, agent_settings: AgentSettings) -> AgentRuntime:
        registry = self.registry(agent_settings)
        llm = self.llm(agent_settings)
        store = MongoStateStore(db)
        svc = Services(db=db, llm=llm, knowledge=self.knowledge(db, agent_settings), settings=agent_settings)
        executor = ToolExecutor(
            registry, store, actor=AGENT_ACTOR,
            permission_policy=ToolPermissionPolicy(role_levels=AGENT_PERMISSIONS,
                                                   tool_overrides={n: {"enabled": o.enabled} for n, o in agent_settings.tool_overrides.items()}),
            approval_policy=approval_policy(agent_settings),
            approval_gate=MongoApprovalGate(db),
            services=svc,
            breakers=self.tool_breakers,
            fault_hook=self.fault_hooks.tool if self.fault_hooks else None,
            redact=redact,
            rng=random.Random(self.seed) if self.seed is not None else None,
        )
        planner = SupportPlanner(llm, set(registry.names()), agent_settings.prompts)
        planner.set_catalog(registry.catalog())
        return AgentRuntime(planner=planner, executor=executor, finalizer=SupportFinalizer(db), store=store,
                            registry=registry, cancellation=store)


# ================================================================ starting work
async def create_session(db: AsyncDatabase, ticket: dict[str, Any], *, created_by: str, agent_settings: AgentSettings,
                         provider: str) -> tuple[dict[str, Any], bool]:
    """Create a QUEUED session unless one is already active for the ticket (no duplicates)."""
    active = await db.agent_sessions.find_one({
        "ticket_id": ticket["_id"],
        "status": {"$nin": [AgentStatus.COMPLETED.value, AgentStatus.FAILED.value, AgentStatus.CANCELLED.value]},
    })
    if active:
        return active, False
    sid = ObjectId()
    state = AgentState(
        session_id=str(sid), agent=AGENT_NAME,
        task={"ticket_id": str(ticket["_id"]), "ticket_number": ticket["ticket_number"], "subject": ticket["subject"],
              "body": ticket["body"], "channel": ticket.get("channel", "web")},
        scope={"ticket_id": str(ticket["_id"]), "customer_id": str(ticket["customer_id"])},
        limits=agent_settings.limits,
    )
    now = utcnow()
    session = {"_id": sid, "ticket_id": ticket["_id"], "status": state.status.value, "state": state.model_dump(mode="json"),
               "version": 0, "event_seq": 0, "created_by": created_by, "provider": provider, "created_at": now,
               "updated_at": now, "cancel_requested": False, "outcome": None, "degraded": False}
    await db.agent_sessions.insert_one(session)
    await db.tickets.update_one({"_id": ticket["_id"]}, {"$set": {"latest_session_id": sid, "status": "investigating", "updated_at": now}})
    return session, True
