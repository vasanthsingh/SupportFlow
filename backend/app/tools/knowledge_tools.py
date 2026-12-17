"""Knowledge tools: semantic search, exact policy retrieval and previous tickets."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.harness.registry import Fact, ToolContext, ToolRegistry, ToolResult, ToolSpec
from app.services import tickets as ticket_service
from app.services.knowledge import SOURCE_TYPES
from app.tools import OBJECT_ID_PATTERN, read_retry, scoped_customer, services


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(3, ge=1, le=8)
    source_type: str | None = Field(None, description=f"Optional filter: one of {SOURCE_TYPES}")


class PolicyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_code: str = Field(pattern=r"^[A-Za-z]{2,5}-[A-Za-z]{2,10}-\d{3}$", description="e.g. POL-REFUND-001")


class PreviousTicketsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str = Field(pattern=OBJECT_ID_PATTERN)


async def search_knowledge_base(args: SearchArgs, ctx: ToolContext) -> ToolResult:
    kb = services(ctx).knowledge
    hits = await kb.search(args.query, k=args.top_k, source_type=args.source_type)
    return ToolResult(
        data={"results": hits, "retrieval_backend": kb.backend.name, "embedding_model": kb.embedding_model},
        facts=[Fact(key=f"kb[{h['document_id']}#{h['chunk_index']}]", value=h["title"],
                    description=f"Retrieved company document (score {h['score']})") for h in hits],
        summary=f"{len(hits)} passages: " + ", ".join(f"{h['title']} ({h['score']:.2f})" for h in hits) if hits else "No relevant documents found",
    )


async def retrieve_company_policy(args: PolicyArgs, ctx: ToolContext) -> ToolResult:
    doc = await services(ctx).knowledge.get_policy(args.policy_code)
    return ToolResult(
        data={"policy": {"document_id": str(doc["_id"]), "policy_code": doc["policy_code"], "title": doc["title"],
                         "version": doc.get("version", 1), "content": doc["content"][:3000], "source": "company knowledge base"}},
        facts=[Fact(key=f"policy[{doc['policy_code']}]", value=doc["title"], description="Retrieved company policy (not model knowledge)")],
        summary=f"{doc['policy_code']}: {doc['title']}",
    )


async def search_previous_tickets(args: PreviousTicketsArgs, ctx: ToolContext) -> ToolResult:
    cid = scoped_customer(ctx, args.customer_id)
    current_ticket = ctx.scope.get("ticket_id")
    from bson import ObjectId

    prev = await ticket_service.previous_tickets(services(ctx).db, cid, ObjectId(current_ticket) if current_ticket else None)
    current_category = (ctx.state_view.get("results") or {}).get("s1", {}).get("classification", {}).get("category")
    unresolved = [t for t in prev if t["status"] not in ticket_service.CLOSED_STATUSES]
    same = [t for t in prev if current_category and t.get("category") == current_category]
    same_unresolved = [t for t in same if t["status"] not in ticket_service.CLOSED_STATUSES]
    repeated = len(same) >= 2 or len(same_unresolved) >= 1 or len(unresolved) >= 2
    items = [{"ticket_number": t["ticket_number"], "subject": t["subject"], "status": t["status"],
              "category": t.get("category"), "created_at": t["created_at"].isoformat()} for t in prev]
    return ToolResult(
        data={"tickets": items, "count": len(items), "unresolved_count": len(unresolved),
              "same_category_count": len(same), "repeated_issue": repeated},
        facts=[Fact(key="history.previous_tickets", value=len(items)),
               Fact(key="history.unresolved_tickets", value=len(unresolved)),
               Fact(key="history.repeated_issue", value=repeated, description="Same problem reported before")],
        summary=f"{len(items)} previous tickets, {len(unresolved)} unresolved" + (", repeated issue" if repeated else ""),
    )


def register_tools(registry: ToolRegistry, settings=None) -> None:
    retry = read_retry(settings)
    registry.register(ToolSpec(
        name="search_knowledge_base", description="Semantic search over company documents (FAQ, troubleshooting, product docs, policies). Returns sources.",
        input_model=SearchArgs, handler=search_knowledge_base, category="knowledge", retry_policy=retry, timeout_s=15))
    registry.register(ToolSpec(
        name="retrieve_company_policy", description="Retrieve an exact company policy by code: POL-REFUND-001, POL-SHIP-001, POL-PAY-001, POL-ACCT-001, POL-SUB-001, POL-ESC-001.",
        input_model=PolicyArgs, handler=retrieve_company_policy, category="knowledge", retry_policy=retry, timeout_s=5))
    registry.register(ToolSpec(
        name="search_previous_tickets", description="The customer's previous support tickets, unresolved count and whether the issue is repeated.",
        input_model=PreviousTicketsArgs, handler=search_previous_tickets, category="knowledge", retry_policy=retry, timeout_s=5))
