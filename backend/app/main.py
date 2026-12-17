"""FastAPI application: lifespan, middleware, error handling, health checks, routers.

Run:  uvicorn app.main:app --reload
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError

from app.agent.support_agent import AgentFactory
from app.config import Settings, get_settings
from app.db import initialize_database, mongo, utcnow
from app.harness.errors import FailureKind, HarnessError, NotFoundError
from app.observability import setup_logging, setup_tracing
from app.security import decode_token, rate_limiter
from app.services.analytics import LATENCY_BUCKETS_MS
from app.services.approvals import ApprovalConflict
from app.worker import JobQueue, Worker

log = logging.getLogger("supportflow.api")

STATUS_BY_KIND = {
    FailureKind.VALIDATION: 422,
    FailureKind.AUTHORIZATION: 403,
    FailureKind.AUTHENTICATION: 401,
    FailureKind.BUSINESS_RULE: 422,
    FailureKind.PERMANENT: 400,
    FailureKind.DEPENDENCY: 503,
    FailureKind.TRANSIENT: 409,  # ConcurrencyError
    FailureKind.MODEL: 502,
}


def error_body(code: str, message: str, request: Request, details: Any = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": details,
                      "request_id": getattr(request.state, "request_id", None)}}


def create_app(env: Settings | None = None, *, fault_hooks: Any = None) -> FastAPI:
    env = env or get_settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(env)
        setup_tracing(env, "api")
        if mongo.client is None:
            mongo.connect(env.mongodb_uri, env.mongodb_db, env.mongodb_timeout_ms)
        try:
            await initialize_database(mongo.db)
        except PyMongoError as exc:  # start anyway; readiness reports the problem
            log.error("database initialization failed", extra={"error": str(exc)[:200]})
        index_task = None
        if env.vector_search_backend == "atlas":
            index_task = asyncio.create_task(_ensure_atlas_index(app))  # in the background: never blocks startup
        worker_task = None
        if env.embedded_worker:
            app.state.worker = Worker(mongo.db, env, app.state.factory)
            worker_task = asyncio.create_task(app.state.worker.run_forever())
        log.info("api started", extra={"provider": env.resolved_llm_provider, "embedded_worker": env.embedded_worker})
        yield
        if index_task and not index_task.done():
            index_task.cancel()
        if worker_task:
            app.state.worker.stop()
            await worker_task
        await mongo.close()

    app = FastAPI(
        title="SupportFlow API",
        version="1.0.0",
        description="Autonomous customer-support agent harness. Authenticate via POST /api/auth/login (cookie) "
                    "or POST /api/auth/token (bearer).",
        lifespan=lifespan,
    )
    app.state.env = env
    app.state.factory = AgentFactory(env, fault_hooks=fault_hooks)
    app.state.started_at = time.time()

    app.add_middleware(
        CORSMiddleware, allow_origins=env.cors_origins, allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"], allow_headers=["content-type", "x-csrf-token", "idempotency-key", "authorization"],
    )

    @app.middleware("http")
    async def request_pipeline(request: Request, call_next):
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        path = request.url.path
        # Rate limiting per user (from the session token) or per client IP.
        if path.startswith("/api/"):
            key = request.client.host if request.client else "unknown"
            token = request.cookies.get("sf_session")
            if token:
                with contextlib.suppress(HTTPException):
                    key = "user:" + decode_token(token)["sub"]
            is_login = path in ("/api/auth/login", "/api/auth/token")
            allowed, retry_after = rate_limiter.hit(
                f"{'login' if is_login else 'api'}:{key}",
                env.login_rate_limit_per_minute if is_login else env.rate_limit_per_minute,
            )
            if not allowed:
                return JSONResponse(error_body("rate_limited", "Too many requests", request),
                                    status_code=429, headers={"Retry-After": str(retry_after)})
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - last-resort handler
            log.exception("unhandled error", extra={"path": path})
            response = JSONResponse(error_body("internal_error", "Internal server error", request), status_code=500)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["x-request-id"] = request.state.request_id
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["x-frame-options"] = "DENY"
        response.headers["referrer-policy"] = "same-origin"
        if path.startswith("/api/") and not path.endswith("/events"):
            task = asyncio.create_task(_record_metric(response.status_code, elapsed_ms))
            _background.add(task)
            task.add_done_callback(_background.discard)
        return response

    @app.exception_handler(HarnessError)
    async def harness_error(request: Request, exc: HarnessError):
        if isinstance(exc, ApprovalConflict):
            return JSONResponse(error_body("conflict", str(exc), request), status_code=409)
        status = 404 if isinstance(exc, NotFoundError) else STATUS_BY_KIND.get(exc.kind, 400)
        code = "not_found" if status == 404 else exc.kind.value
        return JSONResponse(error_body(code, str(exc), request, exc.details), status_code=status)

    @app.exception_handler(PyMongoError)
    async def db_error(request: Request, exc: PyMongoError):
        log.error("database error", extra={"error": str(exc)[:200], "path": request.url.path})
        return JSONResponse(error_body("dependency_unavailable", "Database unavailable, please retry", request), status_code=503)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        code = {401: "unauthenticated", 403: "forbidden", 404: "not_found", 409: "conflict"}.get(exc.status_code, "http_error")
        return JSONResponse(error_body(code, str(exc.detail), request), status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = [{"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse(error_body("validation_error", "Invalid request", request, details), status_code=422)

    @app.get("/health/live", tags=["health"])
    async def live() -> dict[str, Any]:
        """Liveness: the process is up and serving. Never depends on external services."""
        return {"status": "ok", "uptime_s": round(time.time() - app.state.started_at, 1)}

    @app.get("/health/ready", tags=["health"])
    async def ready():
        """Readiness: MongoDB is required. Workers and Gemini are reported, not required."""
        checks: dict[str, Any] = {}
        ready_ok = True
        try:
            started = time.perf_counter()
            await asyncio.wait_for(mongo.db.command("ping"), timeout=2)
            checks["mongodb"] = {"status": "up", "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
        except Exception as exc:  # noqa: BLE001
            checks["mongodb"] = {"status": "down", "error": type(exc).__name__}
            ready_ok = False
        if ready_ok:
            cutoff = utcnow().timestamp() - 30
            workers = [w async for w in mongo.db.workers.find({})]
            alive = [w for w in workers if w["heartbeat_at"].timestamp() > cutoff]
            checks["workers"] = {"status": "up" if alive else "none", "count": len(alive),
                                 "note": None if alive else "investigations stay queued (durably) until a worker runs"}
            checks["queue"] = await JobQueue(mongo.db).stats()
        llm = app.state.factory
        checks["llm"] = {"provider": env.resolved_llm_provider, "circuit": llm._llm.breaker.snapshot() if llm._llm else None}
        return JSONResponse({"status": "ready" if ready_ok else "not_ready", "checks": checks}, status_code=200 if ready_ok else 503)

    from app.api import auth, platform, tickets

    for router in (auth.router, tickets.router, platform.router):
        app.include_router(router, prefix=env.api_prefix)
    return app


_background: set[asyncio.Task] = set()


async def _ensure_atlas_index(app: FastAPI) -> None:
    from app.services.settings import load_settings

    try:
        knowledge = app.state.factory.knowledge(mongo.db, await load_settings(mongo.db))
        action = await knowledge.ensure_vector_index()
        log.info("atlas vector index ready", extra={"action": action})
    except Exception as exc:  # noqa: BLE001 - retrieval degrades; readiness and logs show why
        log.error("atlas vector index not ready", extra={"error": str(exc)[:300]})


async def _record_metric(status: int, elapsed_ms: float) -> None:
    """Per-minute request counters for SLIs. Best effort: never fails a request."""
    try:
        now = utcnow().replace(second=0, microsecond=0)
        bucket = next((f"le_{b}" for b in LATENCY_BUCKETS_MS if elapsed_ms <= b), "gt")
        await mongo.db.api_metrics.update_one(
            {"bucket": now.isoformat()},
            {"$inc": {"requests": 1, f"status_{status // 100}xx": 1, f"latency.{bucket}": 1}, "$setOnInsert": {"bucket_at": now}},
            upsert=True,
        )
    except Exception:  # noqa: BLE001
        pass


app = create_app()
