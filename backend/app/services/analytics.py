"""Dashboard metrics and SLIs, computed with MongoDB aggregations (no hardcoded numbers)."""

from __future__ import annotations

import datetime as dt
from typing import Any

from pymongo.asynchronous.database import AsyncDatabase

from app.db import serialize, utcnow

TERMINAL = ["COMPLETED", "FAILED", "CANCELLED"]
LATENCY_BUCKETS_MS = [50, 100, 250, 500, 1000, 2500, 5000]

# Initial SLOs. Assumptions are documented in docs/architecture.md (Reliability).
SLO_TARGETS = {
    "api_availability": 0.995,
    "api_latency_p95_ms": 500,
    "agent_execution_success": 0.95,
    "tool_reliability": 0.99,
    "job_processing_success": 0.99,
}


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


async def overview(db: AsyncDatabase) -> dict[str, Any]:
    total = await db.tickets.count_documents({})
    resolved = await db.tickets.count_documents({"status": {"$in": ["resolved", "closed"]}})
    pending_approvals = await db.approval_requests.count_documents({"status": "pending"})
    res_time = await (await db.tickets.aggregate([
        {"$match": {"resolved_at": {"$ne": None}}},
        {"$group": {"_id": None, "avg_ms": {"$avg": {"$subtract": ["$resolved_at", "$created_at"]}}}},
    ])).to_list(1)
    automated = await db.tickets.count_documents({"status": {"$in": ["resolved", "closed"]}, "resolved_by": "ai"})
    csat = await (await db.tickets.aggregate([
        {"$match": {"csat_score": {"$ne": None}}},
        {"$group": {"_id": None, "avg": {"$avg": "$csat_score"}, "n": {"$sum": 1}}},
    ])).to_list(1)
    by_status = await (await db.tickets.aggregate([{"$group": {"_id": "$status", "n": {"$sum": 1}}}])).to_list(20)
    sessions = await db.agent_sessions.find({}, {"ticket_id": 1, "status": 1, "outcome": 1, "updated_at": 1, "provider": 1}) \
        .sort("updated_at", -1).limit(8).to_list(8)
    ticket_numbers = {t["_id"]: t["ticket_number"] for t in await db.tickets.find(
        {"_id": {"$in": [s["ticket_id"] for s in sessions]}}, {"ticket_number": 1}).to_list(20)}
    audit = await db.audit_logs.find().sort("created_at", -1).limit(12).to_list(12)
    activity = [
        {"type": "agent_session", "at": s["updated_at"], "title": f"{ticket_numbers.get(s['ticket_id'], '?')}: session {s['status'].lower()}",
         "detail": s.get("outcome"), "session_id": str(s["_id"]), "ticket_id": str(s["ticket_id"])}
        for s in sessions
    ] + [
        {"type": "audit", "at": a["created_at"], "title": a["action"], "detail": a["actor"].get("name"),
         "resource_type": a.get("resource_type"), "resource_id": a.get("resource_id")}
        for a in audit
    ]
    activity.sort(key=lambda x: x["at"], reverse=True)
    return {
        "total_tickets": total,
        "open_tickets": total - resolved,
        "resolved_tickets": resolved,
        "pending_approvals": pending_approvals,
        "avg_resolution_hours": round(res_time[0]["avg_ms"] / 3_600_000, 2) if res_time and res_time[0]["avg_ms"] else None,
        "automation_rate": _ratio(automated, resolved),
        "csat_average": round(csat[0]["avg"], 2) if csat else None,
        "csat_responses": csat[0]["n"] if csat else 0,
        "tickets_by_status": {r["_id"]: r["n"] for r in by_status},
        "recent_activity": serialize(activity[:15]),
    }


async def analytics(db: AsyncDatabase, days: int = 30) -> dict[str, Any]:
    since = utcnow() - dt.timedelta(days=days)
    total = await db.tickets.count_documents({})
    resolved = await db.tickets.count_documents({"status": {"$in": ["resolved", "closed"]}})
    outcomes = {r["_id"]: r["n"] for r in await (await db.agent_sessions.aggregate([
        {"$match": {"status": {"$in": TERMINAL}}}, {"$group": {"_id": {"$ifNull": ["$outcome", "$status"]}, "n": {"$sum": 1}}},
    ])).to_list(50)}
    terminal = sum(outcomes.values())
    statuses = {r["_id"]: r["n"] for r in await (await db.agent_sessions.aggregate([{"$group": {"_id": "$status", "n": {"$sum": 1}}}])).to_list(20)}
    session_metrics = await (await db.agent_sessions.aggregate([
        {"$match": {"status": {"$in": TERMINAL}}},
        {"$group": {"_id": None, "avg_seconds": {"$avg": "$metrics.active_seconds"}, "avg_tool_calls": {"$avg": "$metrics.tool_calls"},
                    "tokens": {"$sum": "$metrics.total_tokens"}, "prompt": {"$sum": "$metrics.prompt_tokens"},
                    "completion": {"$sum": "$metrics.completion_tokens"}, "llm_calls": {"$sum": "$metrics.llm_calls"},
                    "llm_latency": {"$sum": "$metrics.llm_latency_ms"}}},
    ])).to_list(1)
    sm = session_metrics[0] if session_metrics else {}
    providers = {r["_id"] or "unknown": r["n"] for r in await (await db.agent_sessions.aggregate([{"$group": {"_id": "$provider", "n": {"$sum": 1}}}])).to_list(10)}
    tool_usage = await (await db.tool_calls.aggregate([
        {"$match": {"status": {"$in": ["succeeded", "failed", "duplicate", "rejected"]}}},
        {"$group": {"_id": "$tool", "calls": {"$sum": 1},
                    "succeeded": {"$sum": {"$cond": [{"$in": ["$status", ["succeeded", "duplicate"]]}, 1, 0]}},
                    "failed": {"$sum": {"$cond": [{"$eq": ["$status", "failed"]}, 1, 0]}},
                    "avg_ms": {"$avg": "$duration_ms"}}},
        {"$sort": {"calls": -1}},
    ])).to_list(100)
    daily = await (await db.tickets.aggregate([
        {"$match": {"created_at": {"$gte": since}}},
        {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}}, "created": {"$sum": 1},
                    "resolved": {"$sum": {"$cond": [{"$in": ["$status", ["resolved", "closed"]]}, 1, 0]}}}},
        {"$sort": {"_id": 1}},
    ])).to_list(400)
    tokens_daily = await (await db.agent_sessions.aggregate([
        {"$match": {"created_at": {"$gte": since}}},
        {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}},
                    "tokens": {"$sum": "$metrics.total_tokens"}, "sessions": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
    ])).to_list(400)
    categories = await (await db.tickets.aggregate([
        {"$match": {"category": {"$ne": None}}}, {"$group": {"_id": "$category", "n": {"$sum": 1}}}, {"$sort": {"n": -1}},
    ])).to_list(20)
    latest_eval = await db.agent_evaluations.find_one({"kind": "run"}, sort=[("created_at", -1)])
    automated_ok = outcomes.get("resolved", 0) + outcomes.get("awaiting_customer", 0)
    return {
        "ticket_resolution_rate": _ratio(resolved, total),
        "automation_success_rate": _ratio(automated_ok, terminal),
        "escalation_rate": _ratio(outcomes.get("escalated", 0), terminal),
        "session_outcomes": outcomes,
        "session_statuses": statuses,
        "sessions_by_provider": providers,
        "avg_execution_seconds": round(sm["avg_seconds"], 3) if sm.get("avg_seconds") is not None else None,
        "avg_tool_calls": round(sm["avg_tool_calls"], 2) if sm.get("avg_tool_calls") is not None else None,
        "llm": {"total_tokens": sm.get("tokens", 0), "prompt_tokens": sm.get("prompt", 0), "completion_tokens": sm.get("completion", 0),
                "calls": sm.get("llm_calls", 0),
                "avg_latency_ms": round(sm["llm_latency"] / sm["llm_calls"], 1) if sm.get("llm_calls") else None},
        "tool_usage": [{"tool": t["_id"], "calls": t["calls"], "succeeded": t["succeeded"], "failed": t["failed"],
                        "success_rate": _ratio(t["succeeded"], t["calls"]), "avg_ms": round(t["avg_ms"] or 0, 1)} for t in tool_usage],
        "daily_tickets": [{"date": d["_id"], "created": d["created"], "resolved": d["resolved"]} for d in daily],
        "daily_tokens": [{"date": d["_id"], "tokens": d["tokens"], "sessions": d["sessions"]} for d in tokens_daily],
        "categories": [{"category": c["_id"], "count": c["n"]} for c in categories],
        "latest_evaluation": serialize(latest_eval) if latest_eval else None,
    }


def _percentile_from_buckets(buckets: dict[str, int], pct: float) -> float | None:
    total = sum(buckets.values())
    if not total:
        return None
    target = total * pct
    running = 0
    for bound in LATENCY_BUCKETS_MS:
        running += buckets.get(f"le_{bound}", 0)
        if running >= target:
            return float(bound)
    return float(LATENCY_BUCKETS_MS[-1]) * 2


async def slo_report(db: AsyncDatabase, hours: int = 24) -> dict[str, Any]:
    since = utcnow() - dt.timedelta(hours=hours)
    rows = await db.api_metrics.find({"bucket_at": {"$gte": since}}).to_list(5000)
    requests = sum(r.get("requests", 0) for r in rows)
    errors_5xx = sum(r.get("status_5xx", 0) for r in rows)
    latency: dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("latency") or {}).items():
            latency[k] = latency.get(k, 0) + v
    sessions = {r["_id"]: r["n"] for r in await (await db.agent_sessions.aggregate([
        {"$match": {"updated_at": {"$gte": since}, "status": {"$in": ["COMPLETED", "FAILED"]}}},
        {"$group": {"_id": "$status", "n": {"$sum": 1}}}])).to_list(5)}
    tools = {r["_id"]: r["n"] for r in await (await db.tool_calls.aggregate([
        {"$match": {"status": {"$in": ["succeeded", "failed"]}}},
        # Validation/authorization/business-rule failures are correct refusals, not unreliability.
        {"$match": {"$or": [{"status": "succeeded"}, {"error_kind": {"$in": ["transient", "dependency", "permanent", "model"]}}]}},
        {"$group": {"_id": "$status", "n": {"$sum": 1}}}])).to_list(5)}
    jobs = {r["_id"]: r["n"] for r in await (await db.jobs.aggregate([
        {"$match": {"created_at": {"$gte": since}}}, {"$group": {"_id": "$status", "n": {"$sum": 1}}}])).to_list(10)}
    queue_wait = await (await db.jobs.aggregate([
        {"$match": {"created_at": {"$gte": since}, "first_claimed_at": {"$ne": None}}},
        {"$group": {"_id": None, "avg_ms": {"$avg": {"$subtract": ["$first_claimed_at", "$created_at"]}}}}])).to_list(1)
    indicators = {
        "api_availability": _ratio(requests - errors_5xx, requests),
        "api_latency_p95_ms": _percentile_from_buckets(latency, 0.95),
        "agent_execution_success": _ratio(sessions.get("COMPLETED", 0), sessions.get("COMPLETED", 0) + sessions.get("FAILED", 0)),
        "tool_reliability": _ratio(tools.get("succeeded", 0), tools.get("succeeded", 0) + tools.get("failed", 0)),
        "job_processing_success": _ratio(jobs.get("done", 0), jobs.get("done", 0) + jobs.get("dead", 0)),
    }
    result = []
    for name, target in SLO_TARGETS.items():
        value = indicators[name]
        met = None if value is None else (value <= target if name.endswith("_ms") else value >= target)
        result.append({"sli": name, "value": value, "target": target, "met": met})
    return {"window_hours": hours, "requests": requests, "slos": result, "jobs": jobs,
            "avg_queue_wait_ms": round(queue_wait[0]["avg_ms"], 1) if queue_wait else None}
