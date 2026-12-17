"""Platform endpoints: tools, knowledge, analytics, users, settings, audit, chaos, evaluations."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from app.agent.support_agent import AgentFactory
from app.api import Page, agent_settings, factory
from app.db import get_db, oid, serialize, utcnow
from app.harness.errors import BusinessRuleError, NotFoundError
from app.security import ROLES, CurrentUser, audit, hash_password, require
from app.services import analytics as analytics_service
from app.services.knowledge import SOURCE_TYPES, extract_text
from app.services.settings import AgentSettings, save_settings

router = APIRouter()
POLICY_CODE_PATTERN = r"^[A-Z]{2,5}-[A-Z]{2,10}-\d{3}$"


# ================================================================ tools
async def _tool_stats() -> dict[str, dict[str, Any]]:
    rows = await (await get_db().tool_calls.aggregate([
        {"$match": {"status": {"$in": ["succeeded", "failed", "duplicate", "rejected"]}}},
        {"$group": {"_id": {"tool": "$tool", "status": "$status", "kind": "$error_kind"}, "n": {"$sum": 1},
                    "ms": {"$avg": "$duration_ms"}, "retries": {"$sum": {"$max": [0, {"$subtract": [{"$ifNull": ["$attempts", 1]}, 1]}]}}}},
    ])).to_list(1000)
    stats: dict[str, dict[str, Any]] = {}
    for r in rows:
        s = stats.setdefault(r["_id"]["tool"], {"calls": 0, "succeeded": 0, "failed": 0, "duplicates": 0, "rejected": 0,
                                                "retries": 0, "failures_by_kind": {}, "_ms": [], "avg_duration_ms": None})
        status, n = r["_id"]["status"], r["n"]
        s["calls"] += n
        s["retries"] += r["retries"]
        if status == "succeeded":
            s["succeeded"] += n
            if r["ms"] is not None:
                s["_ms"].append((r["ms"], n))
        elif status == "duplicate":
            s["duplicates"] += n
        elif status == "rejected":
            s["rejected"] += n
        else:
            s["failed"] += n
            kind = r["_id"]["kind"] or "unknown"
            s["failures_by_kind"][kind] = s["failures_by_kind"].get(kind, 0) + n
    for s in stats.values():
        weighted = s.pop("_ms")
        total = sum(n for _, n in weighted)
        s["avg_duration_ms"] = round(sum(ms * n for ms, n in weighted) / total, 1) if total else None
        executed = s["succeeded"] + s["failed"]
        s["success_rate"] = round(s["succeeded"] / executed, 4) if executed else None
    return stats


@router.get("/tools", tags=["tools"])
async def list_tools(user: CurrentUser = Depends(require("tools:read")), fac: AgentFactory = Depends(factory),
                     settings: AgentSettings = Depends(agent_settings)) -> dict:
    registry = fac.registry(settings)
    stats = await _tool_stats()
    breakers = {b.name.removeprefix("tool:"): b.snapshot() for b in fac.tool_breakers.values()}
    return {"items": [{**spec.describe(), "stats": stats.get(spec.name, {"calls": 0}), "circuit": breakers.get(spec.name)}
                      for spec in registry.all()]}


@router.get("/tools/{name}", tags=["tools"])
async def get_tool(name: str, user: CurrentUser = Depends(require("tools:read")), fac: AgentFactory = Depends(factory),
                   settings: AgentSettings = Depends(agent_settings)) -> dict:
    registry = fac.registry(settings)
    if not registry.has(name):
        raise NotFoundError(f"Tool '{name}' is not registered")
    recent = await get_db().tool_calls.find({"tool": name}).sort("started_at", -1).limit(20).to_list(20)
    return {**registry.get(name).describe(), "stats": (await _tool_stats()).get(name, {"calls": 0}), "recent_calls": serialize(recent)}


# ================================================================ knowledge
class PolicyCreate(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    content: str = Field(min_length=20, max_length=200_000)
    source_type: Literal["policy", "faq", "troubleshooting", "product", "shipping", "refund", "general"] = "policy"
    policy_code: str | None = Field(None, pattern=POLICY_CODE_PATTERN)


def _doc_summary(d: dict[str, Any]) -> dict[str, Any]:
    return serialize({k: v for k, v in d.items() if k != "content"} | {"preview": d.get("content", "")[:240]})


@router.get("/knowledge", tags=["knowledge"])
async def list_knowledge(source_type: str | None = None, include_deleted: bool = False,
                         user: CurrentUser = Depends(require("knowledge:read"))) -> dict:
    query: dict[str, Any] = {} if include_deleted else {"deleted_at": None}
    if source_type:
        query["source_type"] = source_type
    docs = await get_db().knowledge_documents.find(query).sort("created_at", -1).to_list(500)
    return {"items": [_doc_summary(d) for d in docs], "source_types": SOURCE_TYPES}


@router.get("/knowledge/search", tags=["knowledge"])
async def search_knowledge(q: str = Query(min_length=2, max_length=500), k: int = Query(5, ge=1, le=10),
                           source_type: str | None = None, user: CurrentUser = Depends(require("knowledge:read")),
                           fac: AgentFactory = Depends(factory), settings: AgentSettings = Depends(agent_settings)) -> dict:
    kb = fac.knowledge(get_db(), settings)
    results = await kb.search(q, k=k, source_type=source_type, min_score=0.0)
    return {"results": results, "backend": kb.backend.name, "embedding_model": kb.embedding_model}


@router.get("/knowledge/{document_id}", tags=["knowledge"])
async def get_knowledge(document_id: str, user: CurrentUser = Depends(require("knowledge:read"))) -> dict:
    db = get_db()
    doc = await db.knowledge_documents.find_one({"_id": oid(document_id, "document")})
    if not doc:
        raise NotFoundError("Document not found")
    chunks = await db.knowledge_chunks.find({"document_id": doc["_id"]}, {"embedding": 0}).sort("chunk_index", 1).to_list(500)
    return {"document": serialize(doc), "chunks": serialize(chunks)}


@router.post("/knowledge", tags=["knowledge"], status_code=201)
async def add_policy(body: PolicyCreate, request: Request, user: CurrentUser = Depends(require("knowledge:write")),
                     fac: AgentFactory = Depends(factory), settings: AgentSettings = Depends(agent_settings)) -> dict:
    doc = await fac.knowledge(get_db(), settings).add_document(
        title=body.title, content=body.content, source_type=body.source_type, policy_code=body.policy_code, uploaded_by=user.id)
    await audit(user, "knowledge.added", "knowledge_document", str(doc["_id"]), {"title": body.title, "policy_code": body.policy_code}, request)
    return {"document": _doc_summary(doc)}


@router.post("/knowledge/upload", tags=["knowledge"], status_code=201)
async def upload_knowledge(request: Request, file: UploadFile = File(...), title: str | None = Form(None),
                           source_type: str = Form("general"), policy_code: str | None = Form(None),
                           user: CurrentUser = Depends(require("knowledge:write")), fac: AgentFactory = Depends(factory),
                           settings: AgentSettings = Depends(agent_settings)) -> dict:
    limit = request.app.state.env.max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise BusinessRuleError(f"File exceeds {limit // 1000} KB limit")
    text = extract_text(file.filename or "upload.txt", data)
    if policy_code and not re.fullmatch(POLICY_CODE_PATTERN, policy_code):
        raise BusinessRuleError("policy_code must look like POL-REFUND-001")
    doc = await fac.knowledge(get_db(), settings).add_document(
        title=title or (file.filename or "Uploaded document"), content=text, source_type=source_type,
        policy_code=policy_code or None, uploaded_by=user.id, filename=file.filename)
    await audit(user, "knowledge.uploaded", "knowledge_document", str(doc["_id"]),
                {"filename": file.filename, "chunks": doc["chunk_count"], "injection_flagged": doc["injection_flagged"]}, request)
    return {"document": _doc_summary(doc)}


@router.delete("/knowledge/{document_id}", tags=["knowledge"])
async def delete_knowledge(document_id: str, request: Request, user: CurrentUser = Depends(require("knowledge:write")),
                           fac: AgentFactory = Depends(factory), settings: AgentSettings = Depends(agent_settings)) -> dict:
    await fac.knowledge(get_db(), settings).delete(oid(document_id, "document"))
    await audit(user, "knowledge.deleted", "knowledge_document", document_id, None, request)
    return {"ok": True}


@router.post("/knowledge/reindex", tags=["knowledge"])
async def reindex(request: Request, user: CurrentUser = Depends(require("knowledge:write")), fac: AgentFactory = Depends(factory),
                  settings: AgentSettings = Depends(agent_settings)) -> dict:
    kb = fac.knowledge(get_db(), settings)
    chunks = await kb.reindex_all()
    await audit(user, "knowledge.reindexed", "knowledge", None, {"chunks": chunks, "embedding_model": kb.embedding_model}, request)
    return {"chunks": chunks, "embedding_model": kb.embedding_model}


# ================================================================ analytics
@router.get("/analytics", tags=["analytics"])
async def get_analytics(days: int = Query(30, ge=1, le=365), user: CurrentUser = Depends(require("analytics:read"))) -> dict:
    return await analytics_service.analytics(get_db(), days)


@router.get("/analytics/overview", tags=["analytics"])
async def get_overview(user: CurrentUser = Depends(require("analytics:read"))) -> dict:
    return await analytics_service.overview(get_db())


@router.get("/analytics/slo", tags=["analytics"])
async def get_slo(hours: int = Query(24, ge=1, le=720), user: CurrentUser = Depends(require("analytics:read"))) -> dict:
    return await analytics_service.slo_report(get_db(), hours)


# ================================================================ users
class UserCreate(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$", max_length=200)
    name: str = Field(min_length=2, max_length=100)
    role: Literal["admin", "supervisor", "agent", "analyst"]
    password: str = Field(min_length=10, max_length=200)


class UserPatch(BaseModel):
    role: Literal["admin", "supervisor", "agent", "analyst"] | None = None
    active: bool | None = None


@router.get("/users", tags=["users"])
async def list_users(user: CurrentUser = Depends(require("tickets:read_all"))) -> dict:
    docs = await get_db().users.find({}, {"password_hash": 0}).sort("created_at", 1).to_list(500)
    return {"items": serialize(docs), "roles": list(ROLES)}


@router.post("/users", tags=["users"], status_code=201)
async def create_user(body: UserCreate, request: Request, user: CurrentUser = Depends(require("users:manage"))) -> dict:
    db = get_db()
    email = body.email.lower()
    if await db.users.find_one({"email": email}):
        raise BusinessRuleError("A user with this email already exists")
    doc = {"email": email, "name": body.name, "role": body.role, "password_hash": hash_password(body.password),
           "active": True, "created_at": utcnow()}
    doc["_id"] = (await db.users.insert_one(doc)).inserted_id
    await audit(user, "user.created", "user", str(doc["_id"]), {"email": email, "role": body.role}, request)
    doc.pop("password_hash")
    return {"user": serialize(doc)}


@router.patch("/users/{user_id}", tags=["users"])
async def patch_user(user_id: str, body: UserPatch, request: Request, user: CurrentUser = Depends(require("users:manage"))) -> dict:
    if user_id == user.id and (body.active is False or (body.role and body.role != "admin")):
        raise BusinessRuleError("You cannot deactivate or demote your own account")
    changes = body.model_dump(exclude_none=True)
    if not changes:
        raise BusinessRuleError("Nothing to change")
    res = await get_db().users.update_one({"_id": oid(user_id, "user")}, {"$set": changes})
    if not res.matched_count:
        raise NotFoundError("User not found")
    await audit(user, "user.updated", "user", user_id, changes, request)
    return {"ok": True}


# ================================================================ settings
class SettingsUpdate(BaseModel):
    expected_version: int
    settings: AgentSettings


@router.get("/settings", tags=["settings"])
async def get_settings_doc(user: CurrentUser = Depends(require("settings:read")), fac: AgentFactory = Depends(factory),
                           settings: AgentSettings = Depends(agent_settings)) -> dict:
    env = fac.env
    from app.agent.planner import DEFAULT_PROMPTS

    return {
        "settings": settings.model_dump(mode="json"),
        "effective_provider": fac.provider_name(settings),
        "gemini_configured": bool(env.gemini_api_key.get_secret_value()),
        "environment": {"gemini_model": env.gemini_model, "embedding_model": env.gemini_embedding_model,
                        "vector_search_backend": env.vector_search_backend, "worker_concurrency": env.worker_concurrency,
                        "job_max_attempts": env.job_max_attempts, "chaos_enabled": env.chaos_allowed, "environment": env.environment},
        "default_prompts": DEFAULT_PROMPTS,
        "tools": fac.registry(AgentSettings()).names(enabled_only=False),
    }


@router.put("/settings", tags=["settings"])
async def put_settings(body: SettingsUpdate, request: Request, user: CurrentUser = Depends(require("settings:write")),
                       fac: AgentFactory = Depends(factory), current: AgentSettings = Depends(agent_settings)) -> dict:
    known = set(fac.registry(AgentSettings()).names(enabled_only=False))
    unknown = set(body.settings.tool_overrides) - known
    if unknown:
        raise BusinessRuleError(f"Unknown tools in overrides: {sorted(unknown)}")
    if body.settings.llm_provider == "gemini" and not fac.env.gemini_api_key.get_secret_value():
        raise BusinessRuleError("GEMINI_API_KEY is not configured; Gemini cannot be selected")
    for name in ("initiate_refund",):
        o = body.settings.tool_overrides.get(name)
        if o and o.requires_approval is False:
            raise BusinessRuleError("Refunds always require human approval and cannot be configured otherwise")
    saved = await save_settings(get_db(), body.settings, expected_version=body.expected_version, user_id=user.id)
    before, after = current.model_dump(mode="json"), saved.model_dump(mode="json")
    diff = {k: {"from": before.get(k), "to": after.get(k)} for k in after if k != "version" and before.get(k) != after.get(k)}
    await audit(user, "settings.updated", "settings", "agent", {"changes": diff}, request)
    return {"settings": after}


# ================================================================ audit
@router.get("/audit", tags=["audit"])
async def list_audit(action: str | None = None, page: Page = Depends(), user: CurrentUser = Depends(require("audit:read"))) -> dict:
    db = get_db()
    query: dict[str, Any] = {"action": {"$regex": f"^{action}"}} if action and action.replace(".", "").replace("_", "").isalnum() else {}
    total = await db.audit_logs.count_documents(query)
    docs = await db.audit_logs.find(query).sort("created_at", -1).skip(page.skip).limit(page.page_size).to_list(page.page_size)
    return page.wrap(serialize(docs), total)


# ================================================================ chaos (development/test only)
def _chaos_guard(request: Request) -> None:
    if not request.app.state.env.chaos_allowed:
        raise HTTPException(404, "Chaos experiments are disabled (set CHAOS_ENABLED=true outside production)")


@router.get("/chaos/experiments", tags=["chaos"])
async def chaos_experiments(request: Request, user: CurrentUser = Depends(require("chaos:run"))) -> dict:
    _chaos_guard(request)
    from app.chaos import EXPERIMENTS

    return {"items": [{"id": k, "name": v.name, "hypothesis": v.hypothesis} for k, v in EXPERIMENTS.items()]}


@router.post("/chaos/experiments/{experiment_id}/run", tags=["chaos"])
async def chaos_run(experiment_id: str, request: Request, seed: int = Query(7),
                    user: CurrentUser = Depends(require("chaos:run"))) -> dict:
    _chaos_guard(request)
    from app.chaos import EXPERIMENTS, run_experiment

    if experiment_id not in EXPERIMENTS:
        raise NotFoundError(f"Unknown experiment '{experiment_id}'")
    result = await run_experiment(experiment_id, request.app.state.env, seed=seed, triggered_by=user.id)
    await audit(user, "chaos.experiment_run", "chaos", experiment_id, {"passed": result["passed"], "seed": seed}, request)
    return result


@router.get("/chaos/results", tags=["chaos"])
async def chaos_results(request: Request, limit: int = Query(50, ge=1, le=200), user: CurrentUser = Depends(require("chaos:run"))) -> dict:
    _chaos_guard(request)
    docs = await get_db().chaos_results.find().sort("created_at", -1).limit(limit).to_list(limit)
    return {"items": serialize(docs)}


# ================================================================ evaluations
_eval_tasks: set[asyncio.Task] = set()


@router.get("/evaluations", tags=["evaluations"])
async def list_evaluations(user: CurrentUser = Depends(require("analytics:read"))) -> dict:
    docs = await get_db().agent_evaluations.find({"kind": "run"}).sort("created_at", -1).limit(20).to_list(20)
    return {"items": serialize(docs)}


@router.get("/evaluations/{run_id}", tags=["evaluations"])
async def get_evaluation(run_id: str, user: CurrentUser = Depends(require("analytics:read"))) -> dict:
    db = get_db()
    run = await db.agent_evaluations.find_one({"kind": "run", "run_id": run_id})
    if not run:
        raise NotFoundError("Evaluation run not found")
    scenarios = await db.agent_evaluations.find({"kind": "scenario", "run_id": run_id}).sort("scenario_id", 1).to_list(200)
    return {"run": serialize(run), "scenarios": serialize(scenarios)}


@router.post("/evaluations/run", tags=["evaluations"], status_code=202)
async def run_evaluation(request: Request, user: CurrentUser = Depends(require("evaluations:run"))) -> dict:
    """Runs all scenarios in an isolated database (never the live data) in the background."""
    from app.evaluation import new_run_id
    from app.evaluation import run_evaluation as run_eval

    env = request.app.state.env
    run_id = new_run_id()
    task = asyncio.create_task(run_eval(env, run_id=run_id, results_db=get_db()))
    _eval_tasks.add(task)
    task.add_done_callback(_eval_tasks.discard)
    await audit(user, "evaluation.started", "evaluation", run_id, None, request)
    return {"run_id": run_id, "status": "running"}
