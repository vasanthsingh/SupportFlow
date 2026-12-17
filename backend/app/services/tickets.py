"""Tickets and messages."""

from __future__ import annotations

import re
from typing import Any

from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.db import next_sequence, oid, utcnow
from app.harness.errors import BusinessRuleError, NotFoundError
from app.security import CurrentUser

TICKET_STATUSES = ["open", "investigating", "waiting_approval", "pending_customer", "escalated", "resolved", "closed"]
CLOSED_STATUSES = {"resolved", "closed"}


async def create_ticket(
    db: AsyncDatabase,
    *,
    customer_id: ObjectId,
    subject: str,
    body: str,
    channel: str = "web",
    created_by: str | None = None,
    idempotency_key: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Create a ticket and its first customer message. Returns (ticket, created)."""
    customer = await db.customers.find_one({"_id": customer_id, "deleted_at": None})
    if not customer:
        raise NotFoundError("Customer not found")
    if idempotency_key:
        existing = await db.tickets.find_one({"idempotency_key": idempotency_key})
        if existing:
            return existing, False
    now = utcnow()
    number = await next_sequence(db, "ticket_number")
    ticket = {
        "ticket_number": f"TCK-{number}",
        "customer_id": customer_id,
        "subject": subject.strip(),
        "body": body.strip(),
        "channel": channel,
        "status": "open",
        "category": None,
        "priority": None,
        "sentiment": None,
        "urgency": None,
        "classification": None,
        "assigned_to": None,
        "assigned_agent": "SupportFlow AI",
        "latest_session_id": None,
        "escalation": None,
        "csat_score": None,
        "created_by": created_by,
        "idempotency_key": idempotency_key,
        "created_at": now,
        "updated_at": now,
        "resolved_at": None,
    }
    try:
        ticket["_id"] = (await db.tickets.insert_one(ticket)).inserted_id
    except DuplicateKeyError:
        existing = await db.tickets.find_one({"idempotency_key": idempotency_key})
        if existing:
            return existing, False
        raise
    await add_message(db, ticket["_id"], author_type="customer", author_id=str(customer_id), body=body)
    return ticket, True


def visibility_filter(user: CurrentUser) -> dict[str, Any]:
    if user.can("tickets:read_all"):
        return {}
    # Support agents see tickets assigned to them plus the unassigned queue.
    return {"$or": [{"assigned_to": user.id}, {"assigned_to": None}]}


async def get_ticket(db: AsyncDatabase, ticket_id: Any, user: CurrentUser | None = None) -> dict[str, Any]:
    query: dict[str, Any] = {"_id": oid(ticket_id, "ticket")}
    if user is not None:
        query.update(visibility_filter(user))
    ticket = await db.tickets.find_one(query)
    if not ticket:
        raise NotFoundError(f"Ticket {ticket_id} not found")
    return ticket


def build_list_query(user: CurrentUser, *, status: str | None, priority: str | None, category: str | None,
                     sentiment: str | None, search: str | None) -> dict[str, Any]:
    query: dict[str, Any] = dict(visibility_filter(user))
    if status:
        query["status"] = {"$in": status.split(",")}
    if priority:
        query["priority"] = {"$in": priority.split(",")}
    if category:
        query["category"] = category
    if sentiment:
        query["sentiment"] = sentiment
    if search:
        pattern = {"$regex": re.escape(search.strip()[:100]), "$options": "i"}
        query = {"$and": [query, {"$or": [{"subject": pattern}, {"ticket_number": pattern}, {"body": pattern}]}]}
    return query


async def add_message(
    db: AsyncDatabase,
    ticket_id: ObjectId,
    *,
    author_type: str,
    body: str,
    author_id: str | None = None,
    kind: str = "message",
    status: str = "sent",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    msg = {
        "ticket_id": ticket_id,
        "author_type": author_type,
        "author_id": author_id,
        "body": body.strip(),
        "kind": kind,
        "status": status,
        "metadata": metadata or {},
        "created_at": utcnow(),
    }
    msg["_id"] = (await db.messages.insert_one(msg)).inserted_id
    await db.tickets.update_one({"_id": ticket_id}, {"$set": {"updated_at": utcnow()}})
    return msg


async def list_messages(db: AsyncDatabase, ticket_id: ObjectId, limit: int = 200) -> list[dict[str, Any]]:
    return await db.messages.find({"ticket_id": ticket_id}).sort("created_at", 1).limit(limit).to_list(limit)


async def update_status(db: AsyncDatabase, ticket_id: ObjectId, status: str, note: str | None = None) -> dict[str, Any]:
    if status not in TICKET_STATUSES:
        raise BusinessRuleError(f"Unknown ticket status '{status}'")
    now = utcnow()
    update: dict[str, Any] = {"status": status, "updated_at": now}
    if status in CLOSED_STATUSES:
        update["resolved_at"] = now
    ticket = await db.tickets.find_one_and_update(
        {"_id": ticket_id}, {"$set": update}, return_document=ReturnDocument.AFTER
    )
    if not ticket:
        raise NotFoundError("Ticket not found")
    if note:
        await add_message(db, ticket_id, author_type="system", body=note, kind="internal_note")
    return ticket


async def escalate(db: AsyncDatabase, ticket_id: ObjectId, *, reason: str, severity: str, team: str, created_by: str) -> dict[str, Any]:
    escalation = {"reason": reason, "severity": severity, "team": team, "created_by": created_by,
                  "created_at": utcnow(), "status": "open"}
    ticket = await db.tickets.find_one_and_update(
        {"_id": ticket_id},
        {"$set": {"escalation": escalation, "status": "escalated", "updated_at": utcnow()}},
        return_document=ReturnDocument.AFTER,
    )
    if not ticket:
        raise NotFoundError("Ticket not found")
    await add_message(db, ticket_id, author_type="system", kind="internal_note",
                      body=f"Escalated to {team} ({severity}): {reason}")
    return ticket


async def previous_tickets(db: AsyncDatabase, customer_id: ObjectId, exclude: ObjectId | None, limit: int = 10) -> list[dict[str, Any]]:
    query: dict[str, Any] = {"customer_id": customer_id}
    if exclude is not None:
        query["_id"] = {"$ne": exclude}
    return await db.tickets.find(query).sort("created_at", -1).limit(limit).to_list(limit)
