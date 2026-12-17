"""Tickets, agent sessions (incl. live SSE stream) and approvals."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent.support_agent import AgentFactory, MongoStateStore, create_session
from app.api import Page, agent_settings, factory, queue
from app.db import get_db, oid, serialize, utcnow
from app.harness.errors import BusinessRuleError, NotFoundError
from app.harness.state import AgentStatus, is_terminal
from app.security import CurrentUser, audit, current_user, require
from app.services import approvals as approval_service
from app.services import tickets as ticket_service
from app.services.settings import AgentSettings
from app.worker import JobQueue

router = APIRouter(tags=["tickets"])


# ================================================================ schemas
class TicketCreate(BaseModel):
    customer_id: str = Field(pattern=r"^[0-9a-f]{24}$")
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=5, max_length=5000)
    channel: Literal["web", "email", "chat"] = "web"
    investigate: bool | None = Field(None, description="Override the auto-investigate setting")


class MessageCreate(BaseModel):
    body: str = Field(min_length=1, max_length=5000)
    author_type: Literal["staff", "customer"] = "staff"
    kind: Literal["message", "internal_note"] = "message"


class TicketPatch(BaseModel):
    status: Literal["open", "pending_customer", "escalated", "resolved", "closed"] | None = None
    assigned_to: str | None = Field(None, description="User id, or empty string to unassign")


class CsatBody(BaseModel):
    score: int = Field(ge=1, le=5)


class DecisionBody(BaseModel):
    reason: str | None = Field(None, max_length=500)


# ================================================================ helpers
async def visible_ticket(ticket_id: str, user: CurrentUser) -> dict[str, Any]:
    return await ticket_service.get_ticket(get_db(), ticket_id, user)


async def visible_session(session_id: str, user: CurrentUser) -> dict[str, Any]:
    session = await get_db().agent_sessions.find_one({"_id": oid(session_id, "session")})
    if not session:
        raise NotFoundError(f"Session {session_id} not found")
    await visible_ticket(str(session["ticket_id"]), user)
    return session


async def start_investigation(ticket: dict[str, Any], user: CurrentUser, fac: AgentFactory, q: JobQueue,
                              settings: AgentSettings) -> dict[str, Any]:
    session, created = await create_session(get_db(), ticket, created_by=user.id, agent_settings=settings,
                                            provider=fac.provider_name(settings))
    job, enqueued = await q.enqueue("investigate", session["_id"])
    return {"session_id": str(session["_id"]), "status": session["status"], "created": created,
            "job_id": str(job["_id"]), "provider": session["provider"]}


def session_summary(s: dict[str, Any], ticket_number: str | None = None) -> dict[str, Any]:
    state = s.get("state") or {}
    return {
        "id": str(s["_id"]), "ticket_id": str(s["ticket_id"]), "ticket_number": ticket_number,
        "status": s["status"], "outcome": s.get("outcome"), "provider": s.get("provider"), "degraded": s.get("degraded", False),
        "metrics": s.get("metrics", {}), "created_at": serialize(s["created_at"]), "updated_at": serialize(s.get("updated_at")),
        "finished_at": serialize(s.get("finished_at")), "pending_approval": state.get("pending_approval"),
        "phase": (state.get("notes") or {}).get("phase"),
    }


# ================================================================ customers (for the ticket simulator)
@router.get("/customers", tags=["customers"])
async def list_customers(q: str | None = None, user: CurrentUser = Depends(require("tickets:write"))) -> dict:
    query: dict[str, Any] = {"deleted_at": None}
    if q:
        import re

        query["name"] = {"$regex": re.escape(q[:50]), "$options": "i"}
    docs = await get_db().customers.find(query, {"name": 1, "customer_ref": 1, "tier": 1, "email": 1, "story": 1}).sort("customer_ref", 1).to_list(200)
    return {"items": serialize(docs)}


# ================================================================ tickets
@router.post("/tickets", status_code=201)
async def create_ticket(body: TicketCreate, request: Request, idempotency_key: str | None = Header(None, max_length=100),
                        user: CurrentUser = Depends(require("tickets:write")), fac: AgentFactory = Depends(factory),
                        q: JobQueue = Depends(queue), settings: AgentSettings = Depends(agent_settings)) -> dict:
    ticket, created = await ticket_service.create_ticket(
        get_db(), customer_id=oid(body.customer_id, "customer"), subject=body.subject, body=body.body,
        channel=body.channel, created_by=user.id, idempotency_key=idempotency_key,
    )
    investigation = None
    if created:
        await audit(user, "ticket.created", "ticket", str(ticket["_id"]), {"subject": body.subject}, request)
        if body.investigate if body.investigate is not None else settings.auto_investigate_new_tickets:
            investigation = await start_investigation(ticket, user, fac, q, settings)
    return {"ticket": serialize(ticket), "created": created, "investigation": investigation}


@router.get("/tickets")
async def list_tickets(status: str | None = None, priority: str | None = None, category: str | None = None,
                       sentiment: str | None = None, search: str | None = Query(None, max_length=100),
                       sort: Literal["created_at", "-created_at", "priority", "updated_at", "-updated_at"] = "-created_at",
                       page: Page = Depends(), user: CurrentUser = Depends(current_user)) -> dict:
    if not (user.can("tickets:read_all") or user.can("tickets:read_assigned")):
        raise HTTPException(403, "Missing permission to read tickets")
    db = get_db()
    query = ticket_service.build_list_query(user, status=status, priority=priority, category=category, sentiment=sentiment, search=search)
    field = sort.lstrip("-")
    direction = -1 if sort.startswith("-") else 1
    total = await db.tickets.count_documents(query)
    docs = await db.tickets.find(query, {"body": 0}).sort(field, direction).skip(page.skip).limit(page.page_size).to_list(page.page_size)
    customers = {c["_id"]: c for c in await db.customers.find({"_id": {"$in": [d["customer_id"] for d in docs]}}, {"name": 1, "tier": 1}).to_list(200)}
    items = []
    for d in docs:
        c = customers.get(d["customer_id"], {})
        items.append({**serialize(d), "customer_name": c.get("name"), "customer_tier": c.get("tier")})
    return page.wrap(items, total)


@router.get("/tickets/{ticket_id}")
async def get_ticket(ticket_id: str, user: CurrentUser = Depends(current_user)) -> dict:
    db = get_db()
    ticket = await visible_ticket(ticket_id, user)
    customer = await db.customers.find_one({"_id": ticket["customer_id"]})
    messages = await ticket_service.list_messages(db, ticket["_id"])
    session = await db.agent_sessions.find_one({"_id": ticket["latest_session_id"]}) if ticket.get("latest_session_id") else None
    report = await db.resolution_reports.find_one({"session_id": session["_id"]}) if session else None
    tool_calls = await db.tool_calls.find({"session_id": session["_id"]}).sort("started_at", 1).to_list(200) if session else []
    approvals = await db.approval_requests.find({"ticket_id": ticket["_id"]}).sort("requested_at", -1).to_list(50)
    orders = await db.orders.find({"customer_id": ticket["customer_id"]}, {"order_number": 1, "status": 1, "total": 1, "placed_at": 1}) \
        .sort("placed_at", -1).limit(10).to_list(10)
    previous = await ticket_service.previous_tickets(db, ticket["customer_id"], ticket["_id"])
    return {
        "ticket": serialize(ticket),
        "customer": serialize({k: v for k, v in (customer or {}).items() if k not in ("password_hash",)}),
        "orders": serialize(orders),
        "previous_tickets": serialize([{k: t.get(k) for k in ("_id", "ticket_number", "subject", "status", "category", "created_at")} for t in previous]),
        "messages": serialize(messages),
        "session": {**session_summary(session, ticket["ticket_number"]), "plan": (session.get("state") or {}).get("plan"),
                    "assumptions": (session.get("state") or {}).get("assumptions", []),
                    "errors": (session.get("state") or {}).get("errors", [])} if session else None,
        "report": serialize(report),
        "tool_calls": serialize(tool_calls),
        "approvals": serialize(approvals),
    }


@router.get("/tickets/{ticket_id}/messages")
async def get_messages(ticket_id: str, user: CurrentUser = Depends(current_user)) -> dict:
    ticket = await visible_ticket(ticket_id, user)
    return {"items": serialize(await ticket_service.list_messages(get_db(), ticket["_id"]))}


@router.post("/tickets/{ticket_id}/messages", status_code=201)
async def post_message(ticket_id: str, body: MessageCreate, request: Request, user: CurrentUser = Depends(require("tickets:write"))) -> dict:
    db = get_db()
    ticket = await visible_ticket(ticket_id, user)
    author_id = str(ticket["customer_id"]) if body.author_type == "customer" else user.id
    msg = await ticket_service.add_message(db, ticket["_id"], author_type=body.author_type, author_id=author_id,
                                           body=body.body, kind=body.kind, metadata={"entered_by": user.id})
    if body.author_type == "customer" and ticket["status"] in ("pending_customer", "resolved", "closed"):
        await ticket_service.update_status(db, ticket["_id"], "open", "Customer replied; ticket reopened")
    await audit(user, "ticket.message_added", "ticket", ticket_id, {"author_type": body.author_type, "kind": body.kind}, request)
    return {"message": serialize(msg)}


@router.patch("/tickets/{ticket_id}")
async def patch_ticket(ticket_id: str, body: TicketPatch, request: Request, user: CurrentUser = Depends(require("tickets:write"))) -> dict:
    db = get_db()
    ticket = await visible_ticket(ticket_id, user)
    if body.assigned_to is not None:
        if not user.can("tickets:assign"):
            raise HTTPException(403, "Missing permission 'tickets:assign'")
        assignee = None
        if body.assigned_to:
            target = await db.users.find_one({"_id": oid(body.assigned_to, "user"), "active": True})
            if not target or target["role"] not in ("agent", "supervisor", "admin"):
                raise BusinessRuleError("Tickets can only be assigned to active support staff")
            assignee = str(target["_id"])
        await db.tickets.update_one({"_id": ticket["_id"]}, {"$set": {"assigned_to": assignee, "updated_at": utcnow()}})
    if body.status:
        await ticket_service.update_status(db, ticket["_id"], body.status, f"Status set to {body.status} by {user.name}")
        if body.status in ("resolved", "closed"):
            await db.tickets.update_one({"_id": ticket["_id"]}, {"$set": {"resolved_by": "human"}})
    await audit(user, "ticket.updated", "ticket", ticket_id, body.model_dump(exclude_none=True), request)
    return {"ticket": serialize(await db.tickets.find_one({"_id": ticket["_id"]}))}


@router.post("/tickets/{ticket_id}/csat")
async def record_csat(ticket_id: str, body: CsatBody, request: Request, user: CurrentUser = Depends(require("tickets:write"))) -> dict:
    """Simulates the customer's satisfaction survey response."""
    ticket = await visible_ticket(ticket_id, user)
    await get_db().tickets.update_one({"_id": ticket["_id"]}, {"$set": {"csat_score": body.score, "csat_at": utcnow()}})
    await audit(user, "ticket.csat_recorded", "ticket", ticket_id, {"score": body.score}, request)
    return {"ok": True, "score": body.score}


@router.post("/tickets/{ticket_id}/investigate", status_code=202)
async def investigate(ticket_id: str, request: Request, user: CurrentUser = Depends(require("agent:run")),
                      fac: AgentFactory = Depends(factory), q: JobQueue = Depends(queue),
                      settings: AgentSettings = Depends(agent_settings)) -> dict:
    ticket = await visible_ticket(ticket_id, user)
    result = await start_investigation(ticket, user, fac, q, settings)
    await audit(user, "agent.investigation_started" if result["created"] else "agent.investigation_already_active",
                "ticket", ticket_id, {"session_id": result["session_id"]}, request)
    return result


# ================================================================ agent sessions
@router.get("/agent/sessions", tags=["agent"])
async def list_sessions(status: str | None = None, limit: int = Query(30, ge=1, le=100),
                        user: CurrentUser = Depends(require("executions:read"))) -> dict:
    db = get_db()
    query: dict[str, Any] = {}
    if status:
        query["status"] = {"$in": status.split(",")}
    if not user.can("tickets:read_all"):
        visible = await db.tickets.find(ticket_service.visibility_filter(user), {"_id": 1}).to_list(5000)
        query["ticket_id"] = {"$in": [t["_id"] for t in visible]}
    docs = await db.agent_sessions.find(query, {"state.results": 0, "state.facts": 0}).sort("updated_at", -1).limit(limit).to_list(limit)
    numbers = {t["_id"]: t["ticket_number"] for t in await db.tickets.find({"_id": {"$in": [d["ticket_id"] for d in docs]}}, {"ticket_number": 1}).to_list(200)}
    return {"items": [session_summary(d, numbers.get(d["ticket_id"])) for d in docs]}


@router.get("/agent/sessions/{session_id}", tags=["agent"])
async def get_session(session_id: str, user: CurrentUser = Depends(require("executions:read"))) -> dict:
    s = await visible_session(session_id, user)
    ticket = await get_db().tickets.find_one({"_id": s["ticket_id"]}, {"ticket_number": 1, "subject": 1})
    return {**session_summary(s, ticket["ticket_number"] if ticket else None), "subject": ticket and ticket["subject"],
            "state": s.get("state"), "trace_ids": ((s.get("state") or {}).get("notes") or {}).get("trace_ids", [])}


@router.get("/agent/sessions/{session_id}/executions", tags=["agent"])
async def get_executions(session_id: str, after: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=2000),
                         user: CurrentUser = Depends(require("executions:read"))) -> dict:
    s = await visible_session(session_id, user)
    db = get_db()
    events = await db.agent_executions.find({"session_id": s["_id"], "seq": {"$gt": after}}).sort("seq", 1).limit(limit).to_list(limit)
    calls = await db.tool_calls.find({"session_id": s["_id"]}).sort("started_at", 1).to_list(500)
    return {"events": serialize(events), "tool_calls": serialize(calls)}


@router.get("/agent/sessions/{session_id}/events", tags=["agent"], summary="Live execution events (Server-Sent Events)")
async def stream_events(session_id: str, request: Request, after: int = Query(0, ge=0),
                        last_event_id: str | None = Header(None), user: CurrentUser = Depends(require("executions:read"))):
    s = await visible_session(session_id, user)
    db = get_db()
    start = int(last_event_id) if last_event_id and last_event_id.isdigit() else after

    async def stream():
        last = start
        ticks = 0
        yield "retry: 3000\n\n"
        while not await request.is_disconnected():
            events = await db.agent_executions.find({"session_id": s["_id"], "seq": {"$gt": last}}).sort("seq", 1).limit(200).to_list(200)
            for e in events:
                last = e["seq"]
                yield f"id: {last}\ndata: {json.dumps(serialize(e), default=str)}\n\n"
            if not events:
                current = await db.agent_sessions.find_one({"_id": s["_id"]}, {"status": 1})
                if current and is_terminal(AgentStatus(current["status"])):
                    yield f"event: end\ndata: {json.dumps({'status': current['status']})}\n\n"
                    return
                ticks += 1
                if ticks % 30 == 0:
                    yield ": keep-alive\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/agent/sessions/{session_id}/cancel", tags=["agent"])
async def cancel_session(session_id: str, request: Request, user: CurrentUser = Depends(require("agent:run")),
                         fac: AgentFactory = Depends(factory), settings: AgentSettings = Depends(agent_settings)) -> dict:
    s = await visible_session(session_id, user)
    status = AgentStatus(s["status"])
    if is_terminal(status):
        raise BusinessRuleError(f"Session is already {status.value}")
    db = get_db()
    await db.agent_sessions.update_one({"_id": s["_id"]}, {"$set": {"cancel_requested": True}})
    if status in (AgentStatus.QUEUED, AgentStatus.WAITING_FOR_APPROVAL):
        # Not executing right now: cancel directly (a running session stops at its next step).
        runtime = fac.build(db, settings)
        state = await MongoStateStore(db).load_state(session_id)
        await runtime.transition(state, AgentStatus.CANCELLED, f"cancelled by {user.name}")
        await db.approval_requests.update_many({"session_id": s["_id"], "status": "pending"},
                                               {"$set": {"status": "expired", "decision_reason": "Session cancelled"}})
    await audit(user, "agent.session_cancelled", "session", session_id, None, request)
    return {"ok": True}


@router.post("/agent/sessions/{session_id}/retry", tags=["agent"])
async def retry_session(session_id: str, request: Request, user: CurrentUser = Depends(require("agent:run")),
                        fac: AgentFactory = Depends(factory), q: JobQueue = Depends(queue),
                        settings: AgentSettings = Depends(agent_settings)) -> dict:
    """Resume a FAILED session: completed steps are kept, failed ones re-run."""
    s = await visible_session(session_id, user)
    if s["status"] != AgentStatus.FAILED.value:
        raise BusinessRuleError("Only FAILED sessions can be retried")
    await fac.build(get_db(), settings).request_retry(session_id)
    job, _ = await q.enqueue("retry", s["_id"])
    await audit(user, "agent.session_retried", "session", session_id, None, request)
    return {"ok": True, "job_id": str(job["_id"])}


# ================================================================ approvals
@router.get("/approvals", tags=["approvals"])
async def list_approvals(status: str | None = "pending", page: Page = Depends(), user: CurrentUser = Depends(require("approvals:read"))) -> dict:
    db = get_db()
    query: dict[str, Any] = {}
    if status and status != "all":
        query["status"] = {"$in": status.split(",")}
    total = await db.approval_requests.count_documents(query)
    docs = await db.approval_requests.find(query).sort("requested_at", -1).skip(page.skip).limit(page.page_size).to_list(page.page_size)
    numbers = {t["_id"]: t["ticket_number"] for t in await db.tickets.find({"_id": {"$in": [d["ticket_id"] for d in docs]}}, {"ticket_number": 1}).to_list(200)}
    items = [{**serialize(d), "ticket_number": numbers.get(d["ticket_id"])} for d in docs]
    return page.wrap(items, total)


async def _decide(approval_id: str, approve: bool, body: DecisionBody, request: Request, user: CurrentUser, q: JobQueue) -> dict:
    doc = await approval_service.decide(get_db(), approval_id, user, approve=approve, reason=body.reason)
    await audit(user, f"approval.{'approved' if approve else 'rejected'}", "approval", approval_id,
                {"tool": doc["tool"], "reason": body.reason, "session_id": str(doc["session_id"])}, request)
    job, enqueued = await q.enqueue("resume", doc["session_id"])
    return {"approval": serialize(doc), "resume_job_id": str(job["_id"]), "resume_enqueued": enqueued}


@router.post("/approvals/{approval_id}/approve", tags=["approvals"])
async def approve(approval_id: str, request: Request, body: DecisionBody | None = None,
                  user: CurrentUser = Depends(require("approvals:decide")), q: JobQueue = Depends(queue)) -> dict:
    return await _decide(approval_id, True, body or DecisionBody(), request, user, q)


@router.post("/approvals/{approval_id}/reject", tags=["approvals"])
async def reject(approval_id: str, body: DecisionBody, request: Request,
                 user: CurrentUser = Depends(require("approvals:decide")), q: JobQueue = Depends(queue)) -> dict:
    return await _decide(approval_id, False, body, request, user, q)

