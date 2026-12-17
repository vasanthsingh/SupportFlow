"""Customer tools."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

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
from app.tools import OBJECT_ID_PATTERN, iso, mask_email, read_retry, scoped_customer, services


class CustomerArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str = Field(pattern=OBJECT_ID_PATTERN, description="Customer id from the ticket scope")


class CustomerChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str | None = Field(None, pattern=r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
    phone: str | None = Field(None, max_length=30)
    name: str | None = Field(None, min_length=2, max_length=100)
    address: dict[str, str] | None = None


class UpdateCustomerArgs(CustomerArgs):
    changes: CustomerChanges


def customer_summary(c: dict) -> dict:
    # PII minimisation: the agent gets masked contact details only.
    return {
        "customer_id": str(c["_id"]),
        "customer_ref": c["customer_ref"],
        "name": c["name"],
        "email_masked": mask_email(c["email"]),
        "tier": c["tier"],
        "account_status": c["account_status"],
        "failed_login_attempts": c.get("failed_login_attempts", 0),
        "locked_until": iso(c.get("locked_until")),
        "mfa_enabled": c.get("mfa_enabled", False),
        "member_since": iso(c.get("created_at")),
    }


async def get_customer_details(args: CustomerArgs, ctx: ToolContext) -> ToolResult:
    cid = scoped_customer(ctx, args.customer_id)
    c = await commerce.get_customer(services(ctx).db, cid)
    summary = customer_summary(c)
    return ToolResult(
        data={"customer": summary},
        facts=[
            Fact(key="customer.name", value=c["name"], description="Customer name"),
            Fact(key="customer.tier", value=c["tier"], description="Loyalty tier"),
            Fact(key="customer.account_status", value=c["account_status"], description="Account status"),
            Fact(key="customer.failed_login_attempts", value=summary["failed_login_attempts"], description="Recent failed sign-ins"),
        ],
        summary=f"{c['name']} ({c['tier']}), account {c['account_status']}",
    )


async def get_customer_history(args: CustomerArgs, ctx: ToolContext) -> ToolResult:
    cid = scoped_customer(ctx, args.customer_id)
    history = await commerce.customer_history(services(ctx).db, cid)
    return ToolResult(
        data={"history": history},
        facts=[Fact(key="customer.order_count", value=history["order_count"], description="Orders placed"),
               Fact(key="customer.open_ticket_count", value=history["open_ticket_count"], description="Open tickets")],
        summary=f"{history['order_count']} orders, {history['ticket_count']} tickets ({history['open_ticket_count']} open)",
    )


async def get_customer_subscription(args: CustomerArgs, ctx: ToolContext) -> ToolResult:
    cid = scoped_customer(ctx, args.customer_id)
    c = await commerce.get_customer(services(ctx).db, cid)
    sub = c.get("subscription")
    if not sub:
        return ToolResult(data={"subscription": None}, facts=[Fact(key="subscription.exists", value=False)], summary="No subscription")
    data = {k: iso(v) for k, v in sub.items()}
    return ToolResult(
        data={"subscription": data},
        facts=[Fact(key="subscription.plan", value=sub["plan"]), Fact(key="subscription.status", value=sub["status"]),
               Fact(key="subscription.renews_at", value=iso(sub.get("renews_at")))],
        summary=f"{sub['plan']} subscription, {sub['status']}",
    )


async def update_customer_details(args: UpdateCustomerArgs, ctx: ToolContext) -> ToolResult:
    cid = scoped_customer(ctx, args.customer_id)
    changes = args.changes.model_dump(exclude_none=True)
    updated = await commerce.update_customer(services(ctx).db, cid, changes)
    verified = all(updated.get(k) == v for k, v in changes.items())  # read-back verification
    return ToolResult(
        data={"customer": customer_summary(updated), "changed_fields": sorted(changes)},
        facts=[Fact(key="customer.updated_fields", value=sorted(changes), description="Profile fields changed")],
        verified=verified,
        summary=f"Updated {', '.join(sorted(changes))}",
    )


def register_tools(registry: ToolRegistry, settings=None) -> None:
    retry = read_retry(settings)
    registry.register(ToolSpec(
        name="get_customer_details", description="Customer profile: tier, account status, sign-in state (masked contact details).",
        input_model=CustomerArgs, handler=get_customer_details, category="customer", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="get_customer_history", description="Order count, lifetime spend and recent support tickets for the customer.",
        input_model=CustomerArgs, handler=get_customer_history, category="customer", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="get_customer_subscription", description="The customer's subscription plan, status and renewal date.",
        input_model=CustomerArgs, handler=get_customer_subscription, category="customer", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="update_customer_details", description="Change the customer's email, phone, name or address. Requires human approval.",
        input_model=UpdateCustomerArgs, handler=update_customer_details, category="customer",
        permission=PermissionLevel.SENSITIVE, risk=RiskLevel.HIGH, idempotency=Idempotency.NATURAL,
        requires_approval=True, timeout_s=5))
