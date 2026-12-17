"""Human-in-the-loop approvals.

The approval engine is plain application code: the model can neither create, approve,
nor skip an approval. A decision is a single atomic ``pending -> approved|rejected``
update, so when two supervisors click at the same time exactly one decision wins and
the other receives a conflict.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.db import oid, utcnow
from app.harness.errors import BusinessRuleError, NotFoundError
from app.harness.permissions import ApprovalDecision, ApprovalDecisionRequirement, ApprovalStatus
from app.harness.registry import ToolSpec
from app.security import CurrentUser

APPROVAL_TTL = dt.timedelta(hours=72)


class ApprovalConflict(BusinessRuleError):
    """The approval was already decided (or expired)."""


def describe_action(tool: str, args: dict[str, Any], customer: dict[str, Any]) -> str:
    who = customer.get("name", "the customer")
    if tool == "initiate_refund":
        return f"Refund ${args['amount']:.2f} on payment {args['transaction_ref']} to {who} ({args.get('reason', '')})"
    if tool == "cancel_order":
        return f"Cancel order {args['order_number']} for {who}: {args.get('reason', '')}"
    if tool == "update_customer_details":
        return f"Change profile fields {sorted(args.get('changes', {}))} for {who}"
    if tool == "send_customer_response":
        return f"Send the AI-drafted reply to {who}"
    if tool == "create_escalation":
        return f"Escalate to {args.get('team')} as {args.get('severity')}: {args.get('reason')}"
    return f"Run {tool} with {args}"


def collect_evidence(tool: str, args: dict[str, Any], view: dict[str, Any]) -> list[dict[str, Any]]:
    """Verified facts relevant to the action, each traceable to the tool call that produced it."""
    refs = {str(v).upper() for v in args.values() if isinstance(v, str)}
    out = []
    for fact in view.get("fact_list", []):
        key = fact["key"]
        relevant = (
            any(ref in key.upper() for ref in refs)
            or key.startswith(("customer.", "policy[", "history.", "refund_eligibility", "delivery[", "ticket.priority"))
        )
        if relevant and not key.startswith("kb["):
            out.append({k: fact[k] for k in ("key", "value", "description", "source_tool", "source_call_id")})
    if tool == "send_customer_response":
        for step_result in view.get("results", {}).values():
            if isinstance(step_result, dict) and "response" in step_result:
                out.append({"key": "response.body", "value": step_result["response"]["body"],
                            "description": "Draft reply to be sent", "source_tool": "generate_response", "source_call_id": None})
    return out[:40]


class MongoApprovalGate:
    def __init__(self, db: AsyncDatabase) -> None:
        self.db = db

    async def request(self, *, session_id: str, step_id: str, tool_call_id: str, spec: ToolSpec, args: dict[str, Any],
                      requirement: ApprovalDecisionRequirement, state_view: dict[str, Any]) -> str:
        session = await self.db.agent_sessions.find_one({"_id": ObjectId(session_id)}, {"ticket_id": 1})
        ticket_id = session["ticket_id"]
        customer_id = ObjectId(state_view["scope"]["customer_id"])
        customer = await self.db.customers.find_one({"_id": customer_id}, {"name": 1, "customer_ref": 1, "tier": 1}) or {}
        now = utcnow()
        doc = {
            "session_id": ObjectId(session_id),
            "ticket_id": ticket_id,
            "customer_id": customer_id,
            "step_id": step_id,
            "tool_call_id": tool_call_id,
            "tool": spec.name,
            "args": args,
            "action_description": describe_action(spec.name, args, customer),
            "reason_required": requirement.reason,
            "risk": requirement.risk.value,
            "customer": {"name": customer.get("name"), "customer_ref": customer.get("customer_ref"), "tier": customer.get("tier")},
            "evidence": collect_evidence(spec.name, args, state_view),
            "status": ApprovalStatus.PENDING.value,
            "requested_at": now,
            "expires_at": now + APPROVAL_TTL,
            "decided_by": None,
            "decided_at": None,
            "decision_reason": None,
            "executed": None,
        }
        try:
            approval_id = (await self.db.approval_requests.insert_one(doc)).inserted_id
        except DuplicateKeyError:  # one request per (session, step): replays reuse it
            existing = await self.db.approval_requests.find_one({"session_id": ObjectId(session_id), "step_id": step_id})
            return str(existing["_id"])
        await self.db.tickets.update_one({"_id": ticket_id}, {"$set": {"status": "waiting_approval", "updated_at": now}})
        await self.db.audit_logs.insert_one({
            "actor": {"type": "agent", "id": f"agent-session:{session_id}", "name": "SupportFlow AI"},
            "action": "approval.requested", "resource_type": "approval", "resource_id": str(approval_id),
            "details": {"tool": spec.name, "risk": requirement.risk.value, "reason": requirement.reason}, "created_at": now,
        })
        return str(approval_id)

    async def get_decision(self, approval_id: str) -> ApprovalDecision:
        doc = await self.db.approval_requests.find_one({"_id": oid(approval_id, "approval")})
        if not doc:
            raise NotFoundError(f"Approval {approval_id} not found")
        if doc["status"] == "pending" and doc["expires_at"] < utcnow():
            doc = await self.db.approval_requests.find_one_and_update(
                {"_id": doc["_id"], "status": "pending"},
                {"$set": {"status": "expired", "decided_at": utcnow(), "decision_reason": "No decision within 72 hours"}},
                return_document=ReturnDocument.AFTER,
            ) or await self.db.approval_requests.find_one({"_id": doc["_id"]})
        return ApprovalDecision(approval_id=approval_id, status=ApprovalStatus(doc["status"]),
                                decided_by=doc.get("decided_by", {}) and doc["decided_by"].get("name"), reason=doc.get("decision_reason"))

    async def mark_executed(self, approval_id: str, tool_call_id: str, ok: bool) -> None:
        await self.db.approval_requests.update_one(
            {"_id": oid(approval_id)}, {"$set": {"executed": {"ok": ok, "tool_call_id": tool_call_id, "at": utcnow()}}}
        )


async def decide(db: AsyncDatabase, approval_id: str, user: CurrentUser, *, approve: bool, reason: str | None) -> dict[str, Any]:
    if not approve and not (reason and reason.strip()):
        raise BusinessRuleError("A reason is required to reject an action")
    status = "approved" if approve else "rejected"
    doc = await db.approval_requests.find_one_and_update(
        {"_id": oid(approval_id, "approval"), "status": "pending", "expires_at": {"$gt": utcnow()}},
        {"$set": {"status": status, "decided_at": utcnow(), "decision_reason": (reason or "").strip() or None,
                  "decided_by": {"id": user.id, "name": user.name, "role": user.role}}},
        return_document=ReturnDocument.AFTER,
    )
    if doc is None:
        existing = await db.approval_requests.find_one({"_id": oid(approval_id, "approval")})
        if not existing:
            raise NotFoundError("Approval not found")
        raise ApprovalConflict(f"Approval already {existing['status']}")
    return doc
