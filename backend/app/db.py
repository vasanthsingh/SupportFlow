"""MongoDB access: connection, helpers, schema validators and indexes.

MongoDB here runs standalone (no replica set), so multi-document transactions are not
available. Every consistency-critical operation is designed as a *single-document
atomic update* instead (conditional find_one_and_update, unique indexes, $inc with
guards). See docs/architecture.md, "Consistency without transactions".
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as dt
import logging
from collections.abc import Iterator
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import ASCENDING, DESCENDING, AsyncMongoClient, IndexModel, ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import CollectionInvalid

from app.harness.errors import NotFoundError

log = logging.getLogger("supportflow.db")


_db_override: contextvars.ContextVar[AsyncDatabase | None] = contextvars.ContextVar("db_override", default=None)


class MongoHolder:
    """Holds the client/database.

    ``override()`` swaps the database for the current async context only. Chaos
    experiments and evaluations use it to point requests at an isolated (or deliberately
    broken) database without affecting requests served to real users.
    """

    def __init__(self) -> None:
        self.client: AsyncMongoClient | None = None
        self._db: AsyncDatabase | None = None

    def connect(self, uri: str, db_name: str, timeout_ms: int = 3000) -> AsyncDatabase:
        self.client = make_client(uri, timeout_ms)
        self._db = self.client[db_name]
        return self._db

    def use(self, client: AsyncMongoClient | None, db: AsyncDatabase) -> None:
        self.client, self._db = client, db

    @contextlib.contextmanager
    def override(self, db: AsyncDatabase) -> Iterator[AsyncDatabase]:
        token = _db_override.set(db)
        try:
            yield db
        finally:
            _db_override.reset(token)

    @property
    def db(self) -> AsyncDatabase:
        override = _db_override.get()
        if override is not None:
            return override
        if self._db is None:
            raise RuntimeError("MongoDB is not connected")
        return self._db

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()
        self.client, self._db = None, None


def make_client(uri: str, timeout_ms: int = 3000) -> AsyncMongoClient:
    return AsyncMongoClient(
        uri,
        serverSelectionTimeoutMS=timeout_ms,
        connectTimeoutMS=timeout_ms,
        socketTimeoutMS=max(timeout_ms * 5, 10_000),
        tz_aware=True,
        appname="supportflow",
    )


mongo = MongoHolder()


def get_db() -> AsyncDatabase:
    return mongo.db


# ---------------------------------------------------------------- helpers
def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def oid(value: Any, entity: str = "resource") -> ObjectId:
    if isinstance(value, ObjectId):
        return value
    try:
        return ObjectId(str(value))
    except (InvalidId, TypeError) as exc:
        raise NotFoundError(f"{entity} '{value}' not found") from exc


def serialize(doc: Any) -> Any:
    """ObjectId/datetime -> str recursively; `_id` becomes `id`."""
    if isinstance(doc, list):
        return [serialize(d) for d in doc]
    if isinstance(doc, dict):
        return {("id" if k == "_id" else k): serialize(v) for k, v in doc.items()}
    if isinstance(doc, ObjectId):
        return str(doc)
    if isinstance(doc, dt.datetime):
        return (doc if doc.tzinfo else doc.replace(tzinfo=dt.UTC)).isoformat()
    return doc


async def next_sequence(db: AsyncDatabase, name: str, start: int = 1000) -> int:
    """Atomic counter used for human-friendly numbers such as TCK-1042."""
    doc = await db.counters.find_one_and_update(
        {"_id": name}, {"$inc": {"value": 1}}, upsert=True, return_document=ReturnDocument.AFTER
    )
    return start + int(doc["value"])


async def paginate(cursor_factory, count_coro, page: int, page_size: int) -> dict[str, Any]:
    total = await count_coro
    items = await cursor_factory().skip((page - 1) * page_size).limit(page_size).to_list(page_size)
    return {"items": serialize(items), "total": total, "page": page, "page_size": page_size,
            "pages": max(1, -(-total // page_size))}


# ---------------------------------------------------------------- schema validation
def _schema(required: list[str], props: dict[str, Any]) -> dict[str, Any]:
    return {"$jsonSchema": {"bsonType": "object", "required": required, "properties": props}}


STR, OID, DATE, NUM = {"bsonType": "string"}, {"bsonType": "objectId"}, {"bsonType": "date"}, {"bsonType": ["double", "int", "long", "decimal"]}

VALIDATORS: dict[str, dict[str, Any]] = {
    "users": _schema(["email", "name", "role", "password_hash", "active", "created_at"], {
        "email": STR, "name": STR, "password_hash": STR, "active": {"bsonType": "bool"},
        "role": {"enum": ["admin", "supervisor", "agent", "analyst"]}, "created_at": DATE}),
    "customers": _schema(["customer_ref", "name", "email", "tier", "account_status", "created_at"], {
        "customer_ref": STR, "name": STR, "email": STR,
        "tier": {"enum": ["standard", "premium", "vip"]},
        "account_status": {"enum": ["active", "locked", "suspended", "pending_verification"]}}),
    "orders": _schema(["order_number", "customer_id", "status", "total", "currency", "placed_at"], {
        "order_number": STR, "customer_id": OID, "total": NUM, "currency": STR, "placed_at": DATE,
        "status": {"enum": ["pending", "processing", "shipped", "in_transit", "delayed", "delivered", "cancelled", "returned", "lost"]}}),
    "payments": _schema(["transaction_ref", "kind", "customer_id", "amount", "currency", "status", "created_at"], {
        "transaction_ref": STR, "kind": {"enum": ["charge", "refund"]}, "customer_id": OID,
        "amount": NUM, "currency": STR,
        "status": {"enum": ["authorized", "captured", "failed", "refunded", "partially_refunded", "pending", "processed", "rejected", "voided"]}}),
    "tickets": _schema(["ticket_number", "customer_id", "subject", "status", "created_at"], {
        "ticket_number": STR, "customer_id": OID, "subject": STR,
        "status": {"enum": ["open", "investigating", "waiting_approval", "pending_customer", "escalated", "resolved", "closed"]},
        "priority": {"enum": ["critical", "high", "medium", "low", None]}}),
    "messages": _schema(["ticket_id", "author_type", "body", "kind", "created_at"], {
        "ticket_id": OID, "body": STR, "author_type": {"enum": ["customer", "staff", "ai", "system"]},
        "kind": {"enum": ["message", "draft", "internal_note"]}}),
    "approval_requests": _schema(["session_id", "ticket_id", "step_id", "tool", "status", "risk", "requested_at"], {
        "status": {"enum": ["pending", "approved", "rejected", "expired"]},
        "risk": {"enum": ["low", "medium", "high", "critical"]}}),
    "agent_sessions": _schema(["ticket_id", "status", "state", "created_at"], {
        "status": {"enum": ["QUEUED", "PLANNING", "RUNNING", "WAITING_FOR_APPROVAL", "RETRYING", "COMPLETED", "FAILED", "CANCELLED"]}}),
    "jobs": _schema(["type", "session_id", "status", "attempts", "available_at"], {
        "status": {"enum": ["queued", "leased", "done", "dead"]}}),
}

TTL_7_DAYS = 7 * 24 * 3600
TTL_30_DAYS = 30 * 24 * 3600

INDEXES: dict[str, list[IndexModel]] = {
    "users": [IndexModel("email", unique=True)],
    "customers": [IndexModel("customer_ref", unique=True), IndexModel("email", unique=True)],
    "orders": [
        IndexModel("order_number", unique=True),
        IndexModel([("customer_id", ASCENDING), ("placed_at", DESCENDING)]),
    ],
    "payments": [
        IndexModel("transaction_ref", unique=True),
        IndexModel([("customer_id", ASCENDING), ("created_at", DESCENDING)]),
        IndexModel("order_id"),
        IndexModel("parent_payment_id"),
        # Second line of defence against duplicate refunds.
        IndexModel("idempotency_key", unique=True, partialFilterExpression={"idempotency_key": {"$type": "string"}}),
    ],
    "tickets": [
        IndexModel("ticket_number", unique=True),
        IndexModel([("status", ASCENDING), ("priority", ASCENDING), ("created_at", DESCENDING)]),
        IndexModel([("customer_id", ASCENDING), ("created_at", DESCENDING)]),
        IndexModel([("assigned_to", ASCENDING), ("status", ASCENDING)]),
        IndexModel("idempotency_key", unique=True, partialFilterExpression={"idempotency_key": {"$type": "string"}}),
    ],
    "messages": [IndexModel([("ticket_id", ASCENDING), ("created_at", ASCENDING)])],
    "knowledge_documents": [
        IndexModel([("source_type", ASCENDING), ("deleted_at", ASCENDING)]),
        IndexModel("policy_code", unique=True, partialFilterExpression={"policy_code": {"$type": "string"}}),
    ],
    "knowledge_chunks": [
        IndexModel([("document_id", ASCENDING), ("chunk_index", ASCENDING)], unique=True),
        IndexModel("embedding_model"),
    ],
    "agent_sessions": [IndexModel([("ticket_id", ASCENDING), ("created_at", DESCENDING)]), IndexModel("status")],
    "agent_executions": [IndexModel([("session_id", ASCENDING), ("seq", ASCENDING)], unique=True)],
    "tool_calls": [
        IndexModel([("session_id", ASCENDING), ("started_at", ASCENDING)]),
        IndexModel([("tool", ASCENDING), ("status", ASCENDING)]),
    ],
    "approval_requests": [
        IndexModel([("status", ASCENDING), ("requested_at", DESCENDING)]),
        # One approval request per plan step: retries can never create a second one.
        IndexModel([("session_id", ASCENDING), ("step_id", ASCENDING)], unique=True),
    ],
    "resolution_reports": [IndexModel("session_id", unique=True), IndexModel("ticket_id")],
    "audit_logs": [
        IndexModel([("created_at", DESCENDING)]),
        IndexModel([("resource_type", ASCENDING), ("resource_id", ASCENDING)]),
    ],
    "agent_evaluations": [IndexModel([("run_id", ASCENDING)]), IndexModel([("created_at", DESCENDING)])],
    "jobs": [
        IndexModel([("status", ASCENDING), ("available_at", ASCENDING)]),
        # At most one active (queued/leased) job per session: duplicate-task prevention.
        IndexModel("dedupe_key", unique=True, partialFilterExpression={"active": True}),
    ],
    "idempotency_records": [
        IndexModel("key", unique=True),
        IndexModel("created_at", expireAfterSeconds=TTL_7_DAYS),
    ],
    "api_metrics": [IndexModel("bucket", unique=True), IndexModel("bucket_at", expireAfterSeconds=TTL_30_DAYS)],
    "chaos_results": [IndexModel([("created_at", DESCENDING)])],
}


async def initialize_database(db: AsyncDatabase) -> None:
    """Create collections with validators and ensure indexes (idempotent)."""
    existing = set(await db.list_collection_names())
    for name, validator in VALIDATORS.items():
        if name not in existing:
            try:
                await db.create_collection(name, validator=validator, validationLevel="moderate")
            except CollectionInvalid:
                pass
        else:
            await db.command({"collMod": name, "validator": validator, "validationLevel": "moderate"})
    for name, models in INDEXES.items():
        await db[name].create_indexes(models)
    log.info("database initialized", extra={"db": db.name})
