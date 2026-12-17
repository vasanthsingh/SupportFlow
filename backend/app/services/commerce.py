"""Simulated e-commerce backend: customers, orders, payments and refunds (MongoDB-backed).

This is the "company system" the agent investigates. Results are read from MongoDB;
writes (refunds, cancellations, profile changes) are real database mutations guarded by
business rules and atomic conditional updates. External effects that do not exist in a
simulation (the payment gateway, the carrier) are explicitly labelled ``simulated``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.db import utcnow
from app.harness.errors import BusinessRuleError, NotFoundError

# ---------------------------------------------------------------- policy constants
# Single source of truth. The seeded policy documents quote these same numbers.
REFUND_WINDOW_DAYS = 30  # refunds allowed up to 30 days after delivery
LATE_DELIVERY_REFUND_DAYS = 7  # undelivered and > 7 days past promise: refund allowed
DELAY_ESCALATION_DAYS = 3  # > 3 days late: open a carrier investigation
LOST_PACKAGE_NO_UPDATE_DAYS = 7  # no tracking update for 7 days: treat as lost
AUTH_HOLD_RELEASE_DAYS = 7  # uncaptured authorizations are released by the bank
NON_REFUNDABLE_CATEGORIES = {"gift_card", "digital"}
CANCELLABLE_STATUSES = {"pending", "processing"}
UPDATABLE_CUSTOMER_FIELDS = {"email", "phone", "address", "name"}


def _days_between(later: dt.datetime, earlier: dt.datetime) -> int:
    return (later.date() - earlier.date()).days


def _aware(value: dt.datetime | None) -> dt.datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=dt.UTC)


# ---------------------------------------------------------------- customers
async def get_customer(db: AsyncDatabase, customer_id: ObjectId) -> dict[str, Any]:
    customer = await db.customers.find_one({"_id": customer_id, "deleted_at": None})
    if not customer:
        raise NotFoundError(f"Customer {customer_id} not found")
    return customer


async def customer_history(db: AsyncDatabase, customer_id: ObjectId) -> dict[str, Any]:
    orders = await db.orders.count_documents({"customer_id": customer_id})
    spent = await (await db.payments.aggregate([
        {"$match": {"customer_id": customer_id, "kind": "charge", "status": {"$in": ["captured", "partially_refunded"]}}},
        {"$group": {"_id": None, "total": {"$sum": "$amount"}}},
    ])).to_list(1)
    tickets = await db.tickets.find({"customer_id": customer_id}).sort("created_at", -1).limit(10).to_list(10)
    open_count = sum(1 for t in tickets if t["status"] not in ("resolved", "closed"))
    return {
        "order_count": orders,
        "lifetime_spend": round(spent[0]["total"], 2) if spent else 0.0,
        "ticket_count": await db.tickets.count_documents({"customer_id": customer_id}),
        "open_ticket_count": open_count,
        "recent_tickets": [
            {"ticket_number": t["ticket_number"], "subject": t["subject"], "status": t["status"],
             "category": t.get("category"), "created_at": t["created_at"].isoformat()}
            for t in tickets
        ],
    }


async def update_customer(db: AsyncDatabase, customer_id: ObjectId, changes: dict[str, Any]) -> dict[str, Any]:
    disallowed = set(changes) - UPDATABLE_CUSTOMER_FIELDS
    if disallowed:
        raise BusinessRuleError(f"Fields not updatable through support: {sorted(disallowed)}")
    if not changes:
        raise BusinessRuleError("No changes requested")
    if "email" in changes:
        clash = await db.customers.find_one({"email": changes["email"], "_id": {"$ne": customer_id}})
        if clash:
            raise BusinessRuleError("Email address is already used by another account")
    updated = await db.customers.find_one_and_update(
        {"_id": customer_id, "deleted_at": None},
        {"$set": {**changes, "updated_at": utcnow()}},
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        raise NotFoundError("Customer not found")
    return updated


# ---------------------------------------------------------------- orders
async def get_order(db: AsyncDatabase, order_number: str) -> dict[str, Any]:
    order = await db.orders.find_one({"order_number": order_number.upper()})
    if not order:
        raise NotFoundError(f"Order {order_number} not found")
    return order


async def list_orders(db: AsyncDatabase, customer_id: ObjectId, limit: int = 10) -> list[dict[str, Any]]:
    return await db.orders.find({"customer_id": customer_id}).sort("placed_at", -1).limit(limit).to_list(limit)


def delivery_assessment(order: dict[str, Any], now: dt.datetime | None = None) -> dict[str, Any]:
    """Compute delivery facts from stored order/shipping data (no guessing)."""
    now = now or utcnow()
    shipping = order.get("shipping") or {}
    promised = _aware(order.get("promised_delivery_date"))
    delivered_at = _aware(order.get("delivered_at"))
    last_event_at = _aware(shipping.get("last_event_at"))
    delivered = order["status"] == "delivered"
    days_late = 0
    if promised and not delivered:
        days_late = max(0, _days_between(now, promised))
    elif promised and delivered_at:
        days_late = max(0, _days_between(delivered_at, promised))
    days_since_update = _days_between(now, last_event_at) if last_event_at else None
    likely_lost = (
        not delivered and order["status"] not in ("cancelled", "returned")
        and days_since_update is not None and days_since_update >= LOST_PACKAGE_NO_UPDATE_DAYS
    ) or order["status"] == "lost"
    return {
        "order_number": order["order_number"],
        "order_status": order["status"],
        "carrier": shipping.get("carrier"),
        "tracking_number": shipping.get("tracking_number"),
        "shipping_status": shipping.get("status"),
        "last_tracking_event": shipping.get("last_event"),
        "last_tracking_event_at": last_event_at.isoformat() if last_event_at else None,
        "days_since_tracking_update": days_since_update,
        "promised_delivery_date": promised.date().isoformat() if promised else None,
        "delivered_at": delivered_at.isoformat() if delivered_at else None,
        "is_delivered": delivered,
        "days_late": days_late,
        "is_late": days_late > 0,
        "needs_carrier_investigation": (not delivered and days_late > DELAY_ESCALATION_DAYS) or likely_lost,
        "likely_lost": likely_lost,
        "eligible_for_late_refund": not delivered and days_late > LATE_DELIVERY_REFUND_DAYS,
        "recent_events": (shipping.get("events") or [])[-5:],
        "carrier_data_source": "simulated carrier feed",
    }


async def cancel_order(db: AsyncDatabase, order_number: str, reason: str) -> dict[str, Any]:
    # Atomic: only succeeds if the order is still in a cancellable state.
    updated = await db.orders.find_one_and_update(
        {"order_number": order_number.upper(), "status": {"$in": sorted(CANCELLABLE_STATUSES)}},
        {"$set": {"status": "cancelled", "cancelled_at": utcnow(), "cancel_reason": reason, "updated_at": utcnow()}},
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        order = await get_order(db, order_number)
        raise BusinessRuleError(
            f"Order {order['order_number']} cannot be cancelled in status '{order['status']}' "
            f"(only {sorted(CANCELLABLE_STATUSES)})"
        )
    return updated


# ---------------------------------------------------------------- payments
async def get_payment(db: AsyncDatabase, transaction_ref: str) -> dict[str, Any]:
    payment = await db.payments.find_one({"transaction_ref": transaction_ref.upper()})
    if not payment:
        raise NotFoundError(f"Transaction {transaction_ref} not found")
    return payment


async def charges_for_order(db: AsyncDatabase, order_id: ObjectId) -> list[dict[str, Any]]:
    return await db.payments.find({"order_id": order_id, "kind": "charge"}).sort("created_at", -1).to_list(20)


async def recent_charges(db: AsyncDatabase, customer_id: ObjectId, limit: int = 10) -> list[dict[str, Any]]:
    return await db.payments.find({"customer_id": customer_id, "kind": "charge"}).sort("created_at", -1).limit(limit).to_list(limit)


async def refunds_for_charge(db: AsyncDatabase, charge_id: ObjectId) -> list[dict[str, Any]]:
    return await db.payments.find({"parent_payment_id": charge_id, "kind": "refund"}).to_list(50)


async def find_associated_order(db: AsyncDatabase, charge: dict[str, Any]) -> dict[str, Any]:
    """Look for the order a charge belongs to: direct link first, then a heuristic match."""
    if charge.get("order_id"):
        order = await db.orders.find_one({"_id": charge["order_id"]})
        if order:
            return {"match": "linked", "order": order}
    created = _aware(charge["created_at"])
    window = dt.timedelta(minutes=30)
    candidate = await db.orders.find_one({
        "customer_id": charge["customer_id"],
        "total": charge["amount"],
        "placed_at": {"$gte": created - window, "$lte": created + window},
    })
    if candidate:
        return {"match": "probable", "order": candidate}
    return {"match": "none", "order": None}


def remaining_refundable(charge: dict[str, Any]) -> float:
    return round(float(charge["amount"]) - float(charge.get("refunded_amount", 0.0)), 2)


async def refund_eligibility(db: AsyncDatabase, charge: dict[str, Any], now: dt.datetime | None = None) -> dict[str, Any]:
    """Apply the refund policy (POL-REFUND-001) to verified data."""
    now = now or utcnow()
    reasons: list[str] = []
    eligible = True
    basis = None
    order = None
    if charge["kind"] != "charge":
        return {"eligible": False, "reasons": ["Only charges can be refunded"], "max_refundable": 0.0, "policy_code": "POL-REFUND-001"}
    if charge["status"] not in ("captured", "partially_refunded"):
        eligible = False
        if charge["status"] == "authorized":
            reasons.append(f"Payment is only authorized, not captured: the hold is released automatically within {AUTH_HOLD_RELEASE_DAYS} days (POL-PAY-001)")
        elif charge["status"] == "refunded":
            reasons.append("Payment has already been fully refunded")
        else:
            reasons.append(f"Payment status '{charge['status']}' is not refundable")
    remaining = remaining_refundable(charge)
    if eligible and remaining <= 0:
        eligible = False
        reasons.append("Nothing left to refund on this payment")

    if eligible:
        assoc = await find_associated_order(db, charge)
        order = assoc["order"]
        if order is None:
            basis = "charge_without_order"
            reasons.append("Payment was captured but no order exists: full refund of the orphaned charge is allowed (POL-PAY-001)")
        else:
            categories = {i.get("category") for i in order.get("items", [])}
            if categories & NON_REFUNDABLE_CATEGORIES:
                eligible = False
                reasons.append(f"Order contains non-refundable items: {sorted(categories & NON_REFUNDABLE_CATEGORIES)}")
            elif order["status"] == "cancelled":
                basis = "order_cancelled"
                reasons.append("Order was cancelled before fulfilment")
            elif order["status"] == "delivered":
                delivered_at = _aware(order.get("delivered_at")) or now
                days = _days_between(now, delivered_at)
                if days <= REFUND_WINDOW_DAYS:
                    basis = "within_return_window"
                    reasons.append(f"Delivered {days} days ago, within the {REFUND_WINDOW_DAYS}-day refund window")
                else:
                    eligible = False
                    reasons.append(f"Delivered {days} days ago, outside the {REFUND_WINDOW_DAYS}-day refund window")
            else:
                assessment = delivery_assessment(order, now)
                if assessment["eligible_for_late_refund"] or assessment["likely_lost"]:
                    basis = "late_or_lost_delivery"
                    reasons.append(
                        f"Order not delivered and {assessment['days_late']} days late"
                        + (" / likely lost" if assessment["likely_lost"] else "")
                        + f" (refund allowed after {LATE_DELIVERY_REFUND_DAYS} days late)"
                    )
                else:
                    eligible = False
                    reasons.append(
                        f"Order is in status '{order['status']}' and only {assessment['days_late']} days late; "
                        f"refunds for undelivered orders start after {LATE_DELIVERY_REFUND_DAYS} days late"
                    )
    return {
        "eligible": eligible,
        "basis": basis,
        "reasons": reasons,
        "max_refundable": remaining if eligible else 0.0,
        "already_refunded": round(float(charge.get("refunded_amount", 0.0)), 2),
        "transaction_ref": charge["transaction_ref"],
        "order_number": order["order_number"] if order else None,
        "policy_code": "POL-REFUND-001",
    }


async def find_refund_by_key(db: AsyncDatabase, idempotency_key: str) -> dict[str, Any] | None:
    return await db.payments.find_one({"idempotency_key": idempotency_key, "kind": "refund"})


async def initiate_refund(
    db: AsyncDatabase,
    *,
    charge: dict[str, Any],
    amount: float,
    reason: str,
    idempotency_key: str,
    approval_id: str | None,
    actor: str,
) -> dict[str, Any]:
    """Issue a (simulated-gateway) refund exactly once.

    Safety without multi-document transactions:
      1. Insert the refund record first, keyed by a unique idempotency key. A duplicate
         request finds the existing record instead of creating a second refund.
      2. Reserve the amount on the charge with ONE conditional atomic update that also
         records the refund id ($ne guard): re-running it after a crash is a no-op, and
         it can never push refunded_amount above the captured amount.
      3. Mark the refund processed, then read both documents back to verify.
    """
    amount = round(float(amount), 2)
    if amount <= 0:
        raise BusinessRuleError("Refund amount must be positive")
    existing = await find_refund_by_key(db, idempotency_key)
    if existing and existing["status"] == "processed":
        return {"refund": existing, "duplicate": True}
    if existing:
        # A previous attempt crashed after recording the refund: resume it, do not re-check
        # eligibility against a balance this very refund may already have reserved.
        refund_id, amount = existing["_id"], existing["amount"]
    else:
        eligibility = await refund_eligibility(db, charge)
        if not eligibility["eligible"]:
            raise BusinessRuleError("Refund not allowed: " + "; ".join(eligibility["reasons"]))
        if amount > eligibility["max_refundable"]:
            raise BusinessRuleError(f"Refund amount {amount} exceeds refundable balance {eligibility['max_refundable']}")
        refund_doc = {
            "transaction_ref": f"RFD-{uuid.uuid4().hex[:10].upper()}",
            "kind": "refund",
            "customer_id": charge["customer_id"],
            "order_id": charge.get("order_id"),
            "parent_payment_id": charge["_id"],
            "amount": amount,
            "currency": charge["currency"],
            "status": "pending",
            "reason": reason,
            "idempotency_key": idempotency_key,
            "approval_id": approval_id,
            "requested_by": actor,
            "gateway": "simulated",
            "created_at": utcnow(),
            "updated_at": utcnow(),
        }
        try:
            refund_id = (await db.payments.insert_one(refund_doc)).inserted_id
        except DuplicateKeyError:
            # A concurrent request with the same key won the race.
            existing = await find_refund_by_key(db, idempotency_key)
            if existing is None:
                raise
            if existing["status"] == "processed":
                return {"refund": existing, "duplicate": True}
            refund_id, amount = existing["_id"], existing["amount"]

    reserved = await db.payments.find_one_and_update(
        {
            "_id": charge["_id"],
            "status": {"$in": ["captured", "partially_refunded"]},
            "refund_ids": {"$ne": refund_id},
            "$expr": {"$lte": [{"$add": [{"$ifNull": ["$refunded_amount", 0]}, amount]}, "$amount"]},
        },
        {"$inc": {"refunded_amount": amount}, "$push": {"refund_ids": refund_id}, "$set": {"updated_at": utcnow()}},
        return_document=ReturnDocument.AFTER,
    )
    if reserved is None:
        current = await db.payments.find_one({"_id": charge["_id"]})
        if not (current and refund_id in current.get("refund_ids", [])):
            await db.payments.update_one({"_id": refund_id}, {"$set": {"status": "rejected", "updated_at": utcnow()}})
            raise BusinessRuleError("Refund rejected: balance already refunded (concurrent or duplicate refund)")
        reserved = current

    new_status = "refunded" if remaining_refundable(reserved) <= 0 else "partially_refunded"
    await db.payments.update_one({"_id": charge["_id"]}, {"$set": {"status": new_status}})
    await db.payments.update_one(
        {"_id": refund_id, "status": "pending"},
        {"$set": {"status": "processed", "processed_at": utcnow(), "gateway_ref": f"SIM-{uuid.uuid4().hex[:12].upper()}", "updated_at": utcnow()}},
    )
    refund = await db.payments.find_one({"_id": refund_id})
    return {"refund": refund, "duplicate": False}
