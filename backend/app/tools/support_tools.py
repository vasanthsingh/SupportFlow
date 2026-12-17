"""Support tools: classification, priority, response generation, escalation, ticket status."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agent import planner as p
from app.harness.errors import HarnessError
from app.harness.registry import (
    Fact,
    Idempotency,
    PermissionLevel,
    RiskLevel,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from app.harness.state import AgentState, Plan
from app.services import tickets as ticket_service
from app.tools import OBJECT_ID_PATTERN, read_retry, scoped_ticket, services

SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class TicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=OBJECT_ID_PATTERN)


class GenerateArgs(TicketArgs):
    attempt: int = Field(1, ge=1, le=20, description="Response revision (a retry produces a new response)")


class EscalationArgs(TicketArgs):
    reason: str = Field(min_length=5, max_length=500)
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    team: Literal["customer_care", "logistics", "billing", "account_security", "trust_and_safety", "technical"] = "customer_care"


class StatusArgs(TicketArgs):
    status: Literal["open", "investigating", "waiting_approval", "pending_customer", "escalated", "resolved", "closed"]
    note: str | None = Field(None, max_length=500)


def state_from_view(view: dict) -> AgentState:
    """Rebuild a read-only AgentState from the view a tool receives."""
    return AgentState(
        session_id=view["session_id"], agent="supportflow", task=view["task"], scope=view["scope"],
        plan=Plan.model_validate(view["plan"]) if view.get("plan") else None, results=view["results"],
        facts=[Fact.model_validate(f) for f in view.get("fact_list", [])], notes=view.get("notes", {}),
        assumptions=view.get("assumptions", []),
    )


# ---------------------------------------------------------------- classify
async def classify_ticket(args: TicketArgs, ctx: ToolContext) -> ToolResult:
    svc = services(ctx)
    tid = scoped_ticket(ctx, args.ticket_id)
    ticket = await ticket_service.get_ticket(svc.db, tid)
    customer = await svc.db.customers.find_one({"_id": ticket["customer_id"]}, {"tier": 1})
    previous = await ticket_service.previous_tickets(svc.db, ticket["customer_id"], tid)
    unresolved = sum(1 for t in previous if t["status"] not in ticket_service.CLOSED_STATUSES)
    context = {"subject": ticket["subject"], "body": ticket["body"], "tier": (customer or {}).get("tier", "standard"),
               "unresolved_previous": unresolved}
    prompt = (p.DEFAULT_PROMPTS["classify"] + "\n\n"
              + p.fence_untrusted("CUSTOMER MESSAGE", f"Subject: {ticket['subject']}\n{ticket['body']}")
              + f"\n\nCustomer tier: {context['tier']}. Unresolved previous tickets: {unresolved}.")
    source = f"llm:{svc.llm.name}"
    try:
        cls, _ = await svc.llm.generate(task="classify", system=p.DEFAULT_PROMPTS["system"], prompt=prompt,
                                        schema=p.TicketClassification, context=context)
    except HarnessError as exc:
        cls = p.heuristic_classify(ticket["subject"], ticket["body"], tier=context["tier"], unresolved_previous=unresolved)
        source = f"heuristic-fallback ({exc.kind.value})"
    # Deterministic guards the model cannot override: regex entities and injection detection.
    regex = p.extract_entities(f"{ticket['subject']}\n{ticket['body']}")
    cls.entities.order_numbers = sorted(set(cls.entities.order_numbers) | set(regex.order_numbers))
    cls.entities.transaction_refs = sorted(set(cls.entities.transaction_refs) | set(regex.transaction_refs))
    cls.injection_suspected = cls.injection_suspected or p.detect_injection(f"{ticket['subject']}\n{ticket['body']}")
    if cls.injection_suspected and not cls.escalation_required:
        cls.escalation_required, cls.escalation_reason = True, "Message contains instructions aimed at the AI system"
    cls.required_tools = [t for t in cls.required_tools if t in p.INVESTIGATION_TOOLS | p.ACTION_TOOLS]
    data = cls.model_dump(mode="json")
    await svc.db.tickets.update_one({"_id": tid}, {"$set": {
        "classification": {**data, "source": source}, "category": cls.category, "priority": cls.priority,
        "sentiment": cls.sentiment, "urgency": cls.urgency, "status": "investigating"}})
    return ToolResult(
        data={"classification": data, "source": source},
        summary=f"{cls.category} / {cls.intent} / {cls.priority} / {cls.sentiment}" + (" / INJECTION SUSPECTED" if cls.injection_suspected else ""),
    )


# ---------------------------------------------------------------- priority
async def calculate_priority(args: TicketArgs, ctx: ToolContext) -> ToolResult:
    """Deterministic scoring from verified data (not model judgement)."""
    svc = services(ctx)
    tid = scoped_ticket(ctx, args.ticket_id)
    ticket = await ticket_service.get_ticket(svc.db, tid)
    customer = await svc.db.customers.find_one({"_id": ticket["customer_id"]})
    previous = await ticket_service.previous_tickets(svc.db, ticket["customer_id"], tid)
    cls = ticket.get("classification") or {}
    factors: list[str] = []
    score = 0
    sentiment = cls.get("sentiment", "neutral")
    if sentiment == "very_negative":
        score += 3
        factors.append("very negative sentiment (+3)")
    elif sentiment == "negative":
        score += 1
        factors.append("negative sentiment (+1)")
    unresolved = sum(1 for t in previous if t["status"] not in ticket_service.CLOSED_STATUSES)
    if unresolved:
        score += min(3, unresolved)
        factors.append(f"{unresolved} unresolved previous tickets (+{min(3, unresolved)})")
    tier = (customer or {}).get("tier", "standard")
    if tier in ("vip", "premium"):
        score += 2 if tier == "vip" else 1
        factors.append(f"{tier} customer (+{2 if tier == 'vip' else 1})")
    if cls.get("category") in ("payment_issue", "refund_request"):
        score += 1
        factors.append("money involved (+1)")
    if cls.get("urgency") == "immediate":
        score += 2
        factors.append("legal/immediate urgency (+2)")
    priority = "critical" if score >= 7 else "high" if score >= 4 else "medium" if score >= 2 else "low"
    previous_priority = ticket.get("priority")
    await svc.db.tickets.update_one({"_id": tid}, {"$set": {"priority": priority, "priority_factors": factors}})
    return ToolResult(
        data={"priority": priority, "score": score, "factors": factors, "previous_priority": previous_priority},
        facts=[Fact(key="ticket.priority", value=priority, description=f"Score {score}: {', '.join(factors) or 'no risk factors'}")],
        summary=f"Priority {previous_priority} -> {priority} (score {score})",
    )


# ---------------------------------------------------------------- response
async def generate_response(args: GenerateArgs, ctx: ToolContext) -> ToolResult:
    svc = services(ctx)
    scoped_ticket(ctx, args.ticket_id)
    state = state_from_view(ctx.state_view)
    v = p.View(state)
    template = p.heuristic_response(state)
    corpus = repr(state.results) + repr(state.task) + repr([f.value for f in state.facts])
    refund_done = any(r["refund"]["status"] == "processed" for r in v.results("initiate_refund"))
    cancel_done = bool(v.results("cancel_order"))
    facts_text = "\n".join(f"- {f.key} = {f.value}" for f in state.facts if not f.key.startswith("kb["))
    policies = [r["policy"]["policy_code"] + ": " + r["policy"]["content"][:800] for r in v.results("retrieve_company_policy")]
    kb = [h["title"] + ": " + h["text"][:500] for r in v.results("search_knowledge_base") for h in r["results"]]
    prompt = "\n\n".join([
        svc.settings.prompts.get("write_response", p.DEFAULT_PROMPTS["write_response"]),
        p.fence_untrusted("CUSTOMER MESSAGE", f"Subject: {state.task.get('subject')}\n{state.task.get('body')}"),
        "VERIFIED FACTS:\n" + facts_text,
        "POLICIES:\n" + "\n".join(policies or ["(none retrieved)"]),
        "KNOWLEDGE BASE:\n" + p.fence_untrusted("DOCUMENTS", "\n".join(kb or ["(none)"])),
        "ASSUMPTIONS (not verified, do not state as fact):\n" + "\n".join(state.assumptions or ["(none)"]),
        f"Suggested resolution_type: {template.resolution_type}; suggested ticket_status: {template.ticket_status}. "
        "Use 'pending_customer' only if you ask the customer a question.",
    ])
    generator = f"llm:{svc.llm.name}"
    rejected: list[str] = []
    try:
        draft, _ = await svc.llm.generate(task="write_response", system=p.DEFAULT_PROMPTS["system"], prompt=prompt,
                                          schema=p.ResponseDraft, context={"state": state})
        rejected = p.grounding_violations(draft.body, corpus, refund_done=refund_done, cancel_done=cancel_done)
        if rejected:
            draft, generator = template, "template-fallback (model draft failed grounding check)"
    except HarnessError as exc:
        draft, generator = template, f"template-fallback ({exc.kind.value})"
    final_violations = p.grounding_violations(draft.body, corpus, refund_done=refund_done, cancel_done=cancel_done)
    return ToolResult(
        data={"response": {**draft.model_dump(), "generator": generator, "grounded": not final_violations,
                           "rejected_violations": rejected, "violations": final_violations}},
        facts=[Fact(key="response.resolution_type", value=draft.resolution_type),
               Fact(key="response.grounded", value=not final_violations, description="Response passed the grounding check")],
        summary=f"{draft.resolution_type} response via {generator}" + (f" (violations: {final_violations})" if final_violations else ""),
    )


# ---------------------------------------------------------------- escalation / status
async def create_escalation(args: EscalationArgs, ctx: ToolContext) -> ToolResult:
    tid = scoped_ticket(ctx, args.ticket_id)
    ticket = await ticket_service.escalate(services(ctx).db, tid, reason=args.reason, severity=args.severity,
                                           team=args.team, created_by=f"agent-session:{ctx.session_id}")
    esc = {**ticket["escalation"], "created_at": ticket["escalation"]["created_at"].isoformat()}
    return ToolResult(
        data={"escalation": esc, "ticket_status": ticket["status"]},
        facts=[Fact(key="escalation.team", value=args.team), Fact(key="escalation.severity", value=args.severity)],
        verified=ticket["status"] == "escalated",
        summary=f"Escalated to {args.team} ({args.severity})",
    )


async def update_ticket_status(args: StatusArgs, ctx: ToolContext) -> ToolResult:
    tid = scoped_ticket(ctx, args.ticket_id)
    db = services(ctx).db
    current = await ticket_service.get_ticket(db, tid)
    status = args.status
    if current.get("escalation") and status == "resolved":
        status = "escalated"  # an open escalation keeps the ticket with humans
    ticket = await ticket_service.update_status(db, tid, status, args.note)
    return ToolResult(
        data={"ticket": {"ticket_number": ticket["ticket_number"], "status": ticket["status"]}},
        facts=[Fact(key="ticket.status", value=ticket["status"])],
        verified=ticket["status"] == status,
        summary=f"{ticket['ticket_number']} -> {ticket['status']}",
    )


def register_tools(registry: ToolRegistry, settings=None) -> None:
    retry = read_retry(settings)
    registry.register(ToolSpec(
        name="classify_ticket", description="Classify category, intent, priority, urgency, sentiment and impact; detect prompt injection.",
        input_model=TicketArgs, handler=classify_ticket, category="support", permission=PermissionLevel.WRITE,
        idempotency=Idempotency.NATURAL, retry_policy=retry, timeout_s=60))
    registry.register(ToolSpec(
        name="calculate_priority", description="Deterministic priority score from sentiment, history, tier and money at stake.",
        input_model=TicketArgs, handler=calculate_priority, category="support", permission=PermissionLevel.WRITE,
        idempotency=Idempotency.NATURAL, retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="generate_response", description="Write a customer reply from verified facts only; drafts failing the grounding check are replaced.",
        input_model=GenerateArgs, handler=generate_response, category="support", retry_policy=retry, timeout_s=60))
    registry.register(ToolSpec(
        name="create_escalation", description="Escalate the ticket to a human team with a reason and severity.",
        input_model=EscalationArgs, handler=create_escalation, category="support", permission=PermissionLevel.WRITE,
        risk=RiskLevel.MEDIUM, idempotency=Idempotency.NATURAL, retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="update_ticket_status", description="Set the ticket status (open, pending_customer, escalated, resolved, ...).",
        input_model=StatusArgs, handler=update_ticket_status, category="support", permission=PermissionLevel.WRITE,
        idempotency=Idempotency.NATURAL, retry_policy=retry, timeout_s=5))
