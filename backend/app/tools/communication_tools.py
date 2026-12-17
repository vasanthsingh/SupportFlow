"""Communication tools: drafts and (simulated-channel) sending."""

from __future__ import annotations

from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field
from pymongo import ReturnDocument

from app.db import utcnow
from app.harness.errors import BusinessRuleError, NotFoundError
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
from app.services import tickets as ticket_service
from app.tools import OBJECT_ID_PATTERN, scoped_ticket, services


class DraftArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=OBJECT_ID_PATTERN)
    body: str = Field(min_length=10, max_length=5000)


class EmailDraftArgs(DraftArgs):
    subject: str | None = Field(None, max_length=200)


class SendArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=OBJECT_ID_PATTERN)
    message_id: str = Field(pattern=OBJECT_ID_PATTERN)


async def _draft(ctx: ToolContext, ticket_id: str, body: str, channel: str, subject: str | None = None) -> ToolResult:
    tid = scoped_ticket(ctx, ticket_id)
    msg = await ticket_service.add_message(
        services(ctx).db, tid, author_type="ai", author_id=f"agent-session:{ctx.session_id}", body=body,
        kind="draft", status="draft", metadata={"channel": channel, "subject": subject, "session_id": ctx.session_id},
    )
    return ToolResult(
        data={"message_id": str(msg["_id"]), "channel": channel, "status": "draft", "body": body},
        facts=[Fact(key="response.draft_message_id", value=str(msg["_id"]))],
        verified=True,
        summary=f"{channel} draft saved",
    )


async def draft_chat_response(args: DraftArgs, ctx: ToolContext) -> ToolResult:
    return await _draft(ctx, args.ticket_id, args.body, "chat")


async def draft_email(args: EmailDraftArgs, ctx: ToolContext) -> ToolResult:
    ticket = await ticket_service.get_ticket(services(ctx).db, scoped_ticket(ctx, args.ticket_id))
    return await _draft(ctx, args.ticket_id, args.body, "email", args.subject or f"Re: {ticket['subject']} [{ticket['ticket_number']}]")


async def send_customer_response(args: SendArgs, ctx: ToolContext) -> ToolResult:
    """Mark a draft as sent through the (simulated) channel. Atomic draft->sent transition,
    so a repeated call can never send the same message twice."""
    db = services(ctx).db
    tid = scoped_ticket(ctx, args.ticket_id)
    now = utcnow()
    msg = await db.messages.find_one_and_update(
        {"_id": ObjectId(args.message_id), "ticket_id": tid, "kind": "draft", "status": "draft"},
        {"$set": {"kind": "message", "status": "sent", "sent_at": now, "metadata.delivery": "simulated channel",
                  "metadata.approval_id": ctx.approval_id}},
        return_document=ReturnDocument.AFTER,
    )
    duplicate = False
    if msg is None:
        msg = await db.messages.find_one({"_id": ObjectId(args.message_id), "ticket_id": tid})
        if msg is None:
            raise NotFoundError("Draft message not found on this ticket")
        if msg["status"] != "sent":
            raise BusinessRuleError(f"Message is '{msg['status']}', not a draft")
        duplicate = True
    # {field: None} matches both missing and null fields.
    await db.tickets.update_one({"_id": tid, "first_response_at": None}, {"$set": {"first_response_at": now}})
    return ToolResult(
        data={"message_id": args.message_id, "status": "sent", "delivery": "simulated channel", "duplicate": duplicate},
        facts=[Fact(key="response.sent", value=True, description="Customer reply delivered (simulated channel)")],
        verified=msg["status"] == "sent",
        summary="Response sent (simulated channel)" + (" [already sent]" if duplicate else ""),
    )


def register_tools(registry: ToolRegistry, settings=None) -> None:
    registry.register(ToolSpec(
        name="draft_chat_response", description="Save a chat reply as a draft on the ticket.",
        input_model=DraftArgs, handler=draft_chat_response, category="communication",
        permission=PermissionLevel.WRITE, idempotency=Idempotency.NATURAL, timeout_s=5))
    registry.register(ToolSpec(
        name="draft_email", description="Save an email reply (with subject) as a draft on the ticket.",
        input_model=EmailDraftArgs, handler=draft_email, category="communication",
        permission=PermissionLevel.WRITE, idempotency=Idempotency.NATURAL, timeout_s=5))
    registry.register(ToolSpec(
        name="send_customer_response", description="Send a drafted reply to the customer. Sensitive replies need human approval.",
        input_model=SendArgs, handler=send_customer_response, category="communication",
        permission=PermissionLevel.SENSITIVE, risk=RiskLevel.MEDIUM, idempotency=Idempotency.NATURAL, timeout_s=5))
