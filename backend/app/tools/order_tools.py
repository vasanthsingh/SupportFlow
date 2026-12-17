"""Order tools."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
from app.services import commerce
from app.tools import OBJECT_ID_PATTERN, ORDER_PATTERN, check_owner, iso, read_retry, scoped_customer, services


class OrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_number: str = Field(pattern=ORDER_PATTERN, description="Order number, e.g. ORD-10001")

    @field_validator("order_number", mode="before")
    @classmethod
    def upper(cls, v: str) -> str:
        return str(v).strip().upper()


class OrderHistoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str = Field(pattern=OBJECT_ID_PATTERN)
    limit: int = Field(10, ge=1, le=50)


class CancelOrderArgs(OrderArgs):
    reason: str = Field(min_length=3, max_length=300)


def order_summary(o: dict) -> dict:
    return {
        "order_number": o["order_number"],
        "status": o["status"],
        "total": o["total"],
        "currency": o["currency"],
        "placed_at": iso(o["placed_at"]),
        "promised_delivery_date": iso(o.get("promised_delivery_date")),
        "delivered_at": iso(o.get("delivered_at")),
        "items": [{k: i.get(k) for k in ("sku", "name", "category", "quantity", "unit_price")} for i in o.get("items", [])],
        "shipping": {k: (o.get("shipping") or {}).get(k) for k in ("carrier", "tracking_number", "status")},
        "payment_ref": o.get("payment_ref"),
    }


async def get_order_details(args: OrderArgs, ctx: ToolContext) -> ToolResult:
    order = await commerce.get_order(services(ctx).db, args.order_number)
    check_owner(ctx, order["customer_id"], f"Order {args.order_number}")
    n = order["order_number"]
    return ToolResult(
        data={"order": order_summary(order)},
        facts=[Fact(key=f"order[{n}].status", value=order["status"], description=f"Status of {n}"),
               Fact(key=f"order[{n}].total", value=order["total"], description=f"Total of {n}"),
               Fact(key=f"order[{n}].promised_delivery_date", value=iso(order.get("promised_delivery_date")))],
        summary=f"{n}: {order['status']}, {order['currency']} {order['total']:.2f}",
    )


async def get_order_history(args: OrderHistoryArgs, ctx: ToolContext) -> ToolResult:
    cid = scoped_customer(ctx, args.customer_id)
    orders = await commerce.list_orders(services(ctx).db, cid, args.limit)
    summaries = [order_summary(o) for o in orders]
    undelivered = [o["order_number"] for o in orders if o["status"] in ("processing", "shipped", "in_transit", "delayed", "lost", "pending")]
    return ToolResult(
        data={"orders": summaries, "count": len(summaries), "undelivered": undelivered},
        facts=[Fact(key="customer.orders", value=[o["order_number"] for o in summaries], description="Customer's recent orders"),
               Fact(key="customer.undelivered_orders", value=undelivered)],
        summary=f"{len(summaries)} orders, undelivered: {', '.join(undelivered) or 'none'}",
    )


async def check_delivery_status(args: OrderArgs, ctx: ToolContext) -> ToolResult:
    order = await commerce.get_order(services(ctx).db, args.order_number)
    check_owner(ctx, order["customer_id"], f"Order {args.order_number}")
    d = commerce.delivery_assessment(order)
    n = d["order_number"]
    return ToolResult(
        data={"delivery": d},
        facts=[Fact(key=f"delivery[{n}].status", value=d["order_status"]),
               Fact(key=f"delivery[{n}].days_late", value=d["days_late"]),
               Fact(key=f"delivery[{n}].carrier", value=d["carrier"]),
               Fact(key=f"delivery[{n}].tracking_number", value=d["tracking_number"]),
               Fact(key=f"delivery[{n}].last_event", value=d["last_tracking_event"]),
               Fact(key=f"delivery[{n}].likely_lost", value=d["likely_lost"])],
        summary=f"{n}: {d['order_status']}, {d['days_late']} days late" + (", likely lost" if d["likely_lost"] else ""),
    )


async def cancel_order(args: CancelOrderArgs, ctx: ToolContext) -> ToolResult:
    db = services(ctx).db
    order = await commerce.get_order(db, args.order_number)
    check_owner(ctx, order["customer_id"], f"Order {args.order_number}")
    updated = await commerce.cancel_order(db, args.order_number, args.reason)
    return ToolResult(
        data={"order": order_summary(updated)},
        facts=[Fact(key=f"order[{updated['order_number']}].status", value=updated["status"], description="Status after cancellation")],
        verified=updated["status"] == "cancelled",
        summary=f"{updated['order_number']} cancelled",
    )


async def verify_cancel(args: CancelOrderArgs, ctx: ToolContext) -> ToolResult | None:
    order = await commerce.get_order(services(ctx).db, args.order_number)
    if order["status"] == "cancelled":
        return ToolResult(data={"order": order_summary(order)}, verified=True, summary="Cancellation found on read-back")
    return None


def register_tools(registry: ToolRegistry, settings=None) -> None:
    retry = read_retry(settings)
    registry.register(ToolSpec(
        name="get_order_details", description="Order status, items, totals, promised delivery date and shipment reference.",
        input_model=OrderArgs, handler=get_order_details, category="order", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="get_order_history", description="The customer's recent orders, including which are not yet delivered.",
        input_model=OrderHistoryArgs, handler=get_order_history, category="order", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="check_delivery_status", description="Carrier tracking for an order: days late, last tracking event, lost-package signals.",
        input_model=OrderArgs, handler=check_delivery_status, category="order", retry_policy=retry, timeout_s=8))
    registry.register(ToolSpec(
        name="cancel_order", description="Cancel an order that has not shipped yet. Requires human approval.",
        input_model=CancelOrderArgs, handler=cancel_order, category="order", permission=PermissionLevel.SENSITIVE,
        risk=RiskLevel.HIGH, idempotency=Idempotency.KEY_REQUIRED, requires_approval=True, verifier=verify_cancel, timeout_s=5))
