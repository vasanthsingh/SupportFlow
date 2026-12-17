"""SupportFlow tools. Each module exposes ``register_tools(registry, settings)``.

Data scoping: a session is bound to one ticket and its customer (``ctx.scope``). Every
tool that reads or changes customer data checks ownership, so a prompt-injected request
such as "look up order ORD-99999" for someone else's order fails with an authorization
error, whatever the model proposes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bson import ObjectId
from pymongo.asynchronous.database import AsyncDatabase

from app.harness.errors import AuthorizationError
from app.harness.llm import ResilientLLM
from app.harness.registry import ToolContext
from app.harness.retry import RetryPolicy
from app.services.knowledge import KnowledgeService
from app.services.settings import AgentSettings

ORDER_PATTERN = r"^ORD-\d{4,6}$"
TXN_PATTERN = r"^(TXN|RFD)-[A-Z0-9]{4,12}$"
OBJECT_ID_PATTERN = r"^[0-9a-f]{24}$"


@dataclass
class Services:
    """What tool handlers may use. Tools never receive raw request or user objects."""

    db: AsyncDatabase
    llm: ResilientLLM
    knowledge: KnowledgeService
    settings: AgentSettings


def services(ctx: ToolContext) -> Services:
    return ctx.services


def scoped_customer(ctx: ToolContext, customer_id: str) -> ObjectId:
    if customer_id != ctx.scope.get("customer_id"):
        raise AuthorizationError("Requested customer is not the customer on this ticket")
    return ObjectId(customer_id)


def check_owner(ctx: ToolContext, owner_id: Any, what: str) -> None:
    if str(owner_id) != ctx.scope.get("customer_id"):
        raise AuthorizationError(f"{what} does not belong to this ticket's customer")


def scoped_ticket(ctx: ToolContext, ticket_id: str) -> ObjectId:
    if ticket_id != ctx.scope.get("ticket_id"):
        raise AuthorizationError("Tools may only act on the ticket being investigated")
    return ObjectId(ticket_id)


def read_retry(settings: AgentSettings | None) -> RetryPolicy:
    if settings is None:
        return RetryPolicy(max_attempts=3, base_delay_s=0.3)
    return RetryPolicy(max_attempts=settings.tool_max_attempts, base_delay_s=settings.tool_base_delay_s)


def iso(value: Any) -> str | None:
    return value.isoformat() if value is not None and hasattr(value, "isoformat") else value


def mask_email(email: str) -> str:
    name, _, domain = email.partition("@")
    return f"{name[:1]}***@{domain}" if domain else "***"
