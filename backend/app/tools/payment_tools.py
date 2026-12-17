"""Payment tools, including the refund operation (the most sensitive tool in the system)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.harness.errors import BusinessRuleError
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
from app.tools import (
    OBJECT_ID_PATTERN,
    ORDER_PATTERN,
    TXN_PATTERN,
    check_owner,
    iso,
    read_retry,
    scoped_customer,
    services,
)


def _upper(v):
    return str(v).strip().upper() if v is not None else v


class PaymentStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_ref: str | None = Field(None, pattern=TXN_PATTERN)
    order_number: str | None = Field(None, pattern=ORDER_PATTERN)
    customer_id: str | None = Field(None, pattern=OBJECT_ID_PATTERN, description="List the customer's recent charges")

    @field_validator("transaction_ref", "order_number", mode="before")
    @classmethod
    def normalize(cls, v):
        return _upper(v)

    @model_validator(mode="after")
    def one_selector(self):
        if sum(x is not None for x in (self.transaction_ref, self.order_number, self.customer_id)) != 1:
            raise ValueError("Provide exactly one of transaction_ref, order_number or customer_id")
        return self


class TransactionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transaction_ref: str = Field(pattern=TXN_PATTERN, description="Transaction reference, e.g. TXN-20001")

    @field_validator("transaction_ref", mode="before")
    @classmethod
    def normalize(cls, v):
        return _upper(v)


class RefundArgs(TransactionArgs):
    amount: float = Field(gt=0, le=100_000)
    reason: str = Field(min_length=3, max_length=300)


def payment_summary(p: dict, order_number: str | None = None) -> dict:
    return {
        "transaction_ref": p["transaction_ref"],
        "kind": p["kind"],
        "amount": p["amount"],
        "currency": p["currency"],
        "status": p["status"],
        "refunded_amount": p.get("refunded_amount", 0.0),
        "method": p.get("method"),
        "created_at": iso(p["created_at"]),
        "order_number": order_number,
        "failure_reason": p.get("failure_reason"),
    }


async def _order_number(db, order_id) -> str | None:
    if not order_id:
        return None
    o = await db.orders.find_one({"_id": order_id}, {"order_number": 1})
    return o["order_number"] if o else None


async def get_payment_status(args: PaymentStatusArgs, ctx: ToolContext) -> ToolResult:
    db = services(ctx).db
    if args.transaction_ref:
        p = await commerce.get_payment(db, args.transaction_ref)
        check_owner(ctx, p["customer_id"], f"Transaction {args.transaction_ref}")
        charges = [p if p["kind"] == "charge" else await db.payments.find_one({"_id": p["parent_payment_id"]})]
    elif args.order_number:
        order = await commerce.get_order(db, args.order_number)
        check_owner(ctx, order["customer_id"], f"Order {args.order_number}")
        charges = await commerce.charges_for_order(db, order["_id"])
    else:
        charges = await commerce.recent_charges(db, scoped_customer(ctx, args.customer_id))  # type: ignore[arg-type]
    payments, refunds, facts = [], [], []
    for charge in charges:
        summary = payment_summary(charge, await _order_number(db, charge.get("order_id")))
        payments.append(summary)
        facts.append(Fact(key=f"payment[{charge['transaction_ref']}].status", value=charge["status"]))
        facts.append(Fact(key=f"payment[{charge['transaction_ref']}].amount", value=charge["amount"]))
        facts.append(Fact(key=f"payment[{charge['transaction_ref']}].refunded_amount", value=charge.get("refunded_amount", 0.0)))
        for r in await commerce.refunds_for_charge(db, charge["_id"]):
            refunds.append({**payment_summary(r), "parent": charge["transaction_ref"], "gateway": r.get("gateway")})
            facts.append(Fact(key=f"refund[{r['transaction_ref']}].status", value=r["status"]))
    return ToolResult(
        data={"payments": payments, "refunds": refunds},
        facts=facts,
        summary="; ".join(f"{p['transaction_ref']} {p['status']} {p['amount']:.2f}" for p in payments) or "No payments found",
    )


async def get_transaction_details(args: TransactionArgs, ctx: ToolContext) -> ToolResult:
    db = services(ctx).db
    p = await commerce.get_payment(db, args.transaction_ref)
    check_owner(ctx, p["customer_id"], f"Transaction {args.transaction_ref}")
    assoc = await commerce.find_associated_order(db, p) if p["kind"] == "charge" else {"match": "n/a", "order": None}
    order = assoc["order"]
    associated = {"match": assoc["match"], "order_number": order["order_number"], "status": order["status"]} if order else None
    # Mismatch: money taken (captured or held) but no order behind it.
    mismatch = p["kind"] == "charge" and p["status"] in ("captured", "authorized") and order is None
    return ToolResult(
        data={"transaction": payment_summary(p, order["order_number"] if order else None), "associated_order": associated,
              "mismatch": mismatch, "gateway_data_source": "simulated payment gateway"},
        facts=[Fact(key=f"payment[{p['transaction_ref']}].status", value=p["status"]),
               Fact(key=f"payment[{p['transaction_ref']}].amount", value=p["amount"]),
               Fact(key=f"payment[{p['transaction_ref']}].associated_order", value=associated["order_number"] if associated else None),
               Fact(key=f"payment[{p['transaction_ref']}].order_mismatch", value=mismatch,
                    description="Payment taken without a corresponding order")],
        summary=f"{p['transaction_ref']}: {p['status']} {p['amount']:.2f}, order: {associated['order_number'] if associated else 'none found'}",
    )


async def check_refund_eligibility(args: TransactionArgs, ctx: ToolContext) -> ToolResult:
    db = services(ctx).db
    p = await commerce.get_payment(db, args.transaction_ref)
    check_owner(ctx, p["customer_id"], f"Transaction {args.transaction_ref}")
    e = await commerce.refund_eligibility(db, p)
    return ToolResult(
        data={"eligibility": e},
        facts=[Fact(key=f"refund_eligibility[{e['transaction_ref']}].eligible", value=e["eligible"]),
               Fact(key=f"refund_eligibility[{e['transaction_ref']}].max_refundable", value=e["max_refundable"]),
               Fact(key=f"refund_eligibility[{e['transaction_ref']}].reasons", value=e["reasons"])],
        summary=("Eligible" if e["eligible"] else "Not eligible") + f": {'; '.join(e['reasons'])}",
    )


async def initiate_refund(args: RefundArgs, ctx: ToolContext) -> ToolResult:
    if not ctx.idempotency_key:
        raise BusinessRuleError("initiate_refund requires an idempotency key")
    db = services(ctx).db
    charge = await commerce.get_payment(db, args.transaction_ref)
    check_owner(ctx, charge["customer_id"], f"Transaction {args.transaction_ref}")
    outcome = await commerce.initiate_refund(
        db, charge=charge, amount=args.amount, reason=args.reason, idempotency_key=ctx.idempotency_key,
        approval_id=ctx.approval_id, actor=f"agent-session:{ctx.session_id}",
    )
    return _refund_result(outcome["refund"], duplicate=outcome["duplicate"])


def _refund_result(refund: dict, duplicate: bool) -> ToolResult:
    processed = refund["status"] == "processed"
    return ToolResult(
        ok=True,
        data={"refund": {**payment_summary(refund), "gateway_ref": refund.get("gateway_ref"), "gateway": "simulated"},
              "duplicate": duplicate},
        facts=[Fact(key=f"refund[{refund['transaction_ref']}].status", value=refund["status"]),
               Fact(key=f"refund[{refund['transaction_ref']}].amount", value=refund["amount"]),
               Fact(key="refund.processed", value=processed, description="Refund confirmed by read-back")],
        verified=processed,
        summary=f"Refund {refund['transaction_ref']} {refund['status']} ({refund['amount']:.2f}, simulated gateway)"
        + (" [duplicate request, no new refund]" if duplicate else ""),
    )


async def verify_refund(args: RefundArgs, ctx: ToolContext) -> ToolResult | None:
    """After a crash: did the refund for this idempotency key complete?"""
    if not ctx.idempotency_key:
        return None
    refund = await commerce.find_refund_by_key(services(ctx).db, ctx.idempotency_key)
    if refund and refund["status"] == "processed":
        return _refund_result(refund, duplicate=True)
    return None  # pending/unknown: the step re-runs and resumes safely via the same key


def register_tools(registry: ToolRegistry, settings=None) -> None:
    retry = read_retry(settings)
    registry.register(ToolSpec(
        name="get_payment_status",
        description="Payment and refund status by transaction_ref, by order_number, or the customer's recent charges (customer_id).",
        input_model=PaymentStatusArgs, handler=get_payment_status, category="payment", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="get_transaction_details", description="Full transaction record and its associated order (detects payment-without-order mismatches).",
        input_model=TransactionArgs, handler=get_transaction_details, category="payment", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="check_refund_eligibility", description="Apply the refund policy to a payment: eligible yes/no, reasons, maximum refundable amount.",
        input_model=TransactionArgs, handler=check_refund_eligibility, category="payment", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="initiate_refund",
        description="Refund a captured payment (simulated gateway). Requires human approval; never retried automatically; exactly-once via idempotency key.",
        input_model=RefundArgs, handler=initiate_refund, category="payment", permission=PermissionLevel.SENSITIVE,
        risk=RiskLevel.CRITICAL, idempotency=Idempotency.KEY_REQUIRED, requires_approval=True, verifier=verify_refund, timeout_s=10))
