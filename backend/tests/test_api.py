"""API integration tests against a real (isolated) MongoDB: auth, RBAC, tickets, the refund workflow end to end."""

from __future__ import annotations

import json

import httpx
import pytest

from tests.conftest import drain

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def ticket_by_subject(db, subject: str) -> dict:
    return await db.tickets.find_one({"subject": subject})


# ---------------------------------------------------------------- health and auth
async def test_health(as_role, app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        assert (await c.get("/health/live")).json()["status"] == "ok"
        ready = await c.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["checks"]["mongodb"]["status"] == "up"


async def test_login_cookie_and_csrf(app, db):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        bad = await c.post("/api/auth/login", json={"email": "admin@supportflow.dev", "password": "wrong"})
        assert bad.status_code == 401
        ok = await c.post("/api/auth/login", json={"email": "admin@supportflow.dev", "password": "Admin#2026"})
        assert ok.status_code == 200 and ok.json()["user"]["role"] == "admin"
        assert (await c.get("/api/auth/me")).json()["user"]["email"] == "admin@supportflow.dev"
        customer = await db.customers.find_one({"customer_ref": "CUS-1001"})
        body = {"customer_id": str(customer["_id"]), "subject": "CSRF test", "body": "Testing the CSRF guard", "investigate": False}
        # Cookie-authenticated writes need the double-submit CSRF header.
        assert (await c.post("/api/tickets", json=body)).status_code == 403
        r = await c.post("/api/tickets", json=body, headers={"x-csrf-token": c.cookies["sf_csrf"]})
        assert r.status_code == 201


async def test_unauthenticated_is_rejected(app, db):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        assert (await c.get("/api/tickets")).status_code == 401


# ---------------------------------------------------------------- RBAC (enforced by the backend, not the UI)
@pytest.mark.parametrize(("role", "method", "path", "expected"), [
    ("analyst", "post", "/api/tickets", 403),
    ("analyst", "post", "/api/knowledge", 403),
    ("agent", "get", "/api/users", 403),
    ("agent", "put", "/api/settings", 403),
    ("supervisor", "get", "/api/audit", 403),
    ("admin", "get", "/api/users", 200),
    ("analyst", "get", "/api/analytics", 200),
])
async def test_rbac(as_role, role, method, path, expected):
    c = await as_role(role)
    r = await getattr(c, method)(path, **({"json": {}} if method in ("post", "put") else {}))
    assert r.status_code == expected, r.text


# ---------------------------------------------------------------- tickets
async def test_ticket_idempotency_and_validation(as_role, db):
    c = await as_role("agent")
    customer = await db.customers.find_one({"customer_ref": "CUS-1002"})
    body = {"customer_id": str(customer["_id"]), "subject": "Idempotent", "body": "Sent twice by a flaky client", "investigate": False}
    a = await c.post("/api/tickets", json=body, headers={"Idempotency-Key": "test-key-1"})
    b = await c.post("/api/tickets", json=body, headers={"Idempotency-Key": "test-key-1"})
    assert a.status_code == 201 and a.json()["ticket"]["id"] == b.json()["ticket"]["id"]
    assert await db.tickets.count_documents({"subject": "Idempotent"}) == 1
    bad = await c.post("/api/tickets", json={**body, "subject": ""})
    assert bad.status_code == 422


async def test_ticket_list_pagination_and_search(as_role):
    c = await as_role("supervisor")
    page = (await c.get("/api/tickets", params={"page_size": 5})).json()
    assert len(page["items"]) == 5 and page["total"] > 5
    found = (await c.get("/api/tickets", params={"search": "blender"})).json()
    assert found["total"] >= 1 and all("blender" in t["subject"].lower() for t in found["items"])


# ---------------------------------------------------------------- the refund workflow end to end
async def test_refund_workflow_with_approval(as_role, db, worker):
    agent, supervisor = await as_role("agent"), await as_role("supervisor")
    ticket = await ticket_by_subject(db, "Refund for headphones")

    r = await agent.post(f"/api/tickets/{ticket['_id']}/investigate")
    assert r.status_code == 202
    sid = r.json()["session_id"]
    dup = await agent.post(f"/api/tickets/{ticket['_id']}/investigate")
    assert dup.json()["session_id"] == sid  # no duplicate session for the same ticket
    await drain(worker)

    session = (await agent.get(f"/api/agent/sessions/{sid}")).json()
    assert session["status"] == "WAITING_FOR_APPROVAL"
    approvals = (await supervisor.get("/api/approvals", params={"status": "pending"})).json()["items"]
    approval = next(a for a in approvals if a["session_id"] == sid)
    assert approval["tool"] == "initiate_refund" and approval["risk"] in ("high", "critical")

    # Agents cannot approve; rejecting needs a reason; the supervisor's decision is final.
    assert (await agent.post(f"/api/approvals/{approval['id']}/approve", json={})).status_code == 403
    assert (await supervisor.post(f"/api/approvals/{approval['id']}/reject", json={})).status_code == 422
    assert (await supervisor.post(f"/api/approvals/{approval['id']}/approve", json={"reason": "verified"})).status_code == 200
    assert (await supervisor.post(f"/api/approvals/{approval['id']}/approve", json={})).status_code == 409
    await drain(worker)

    session = (await agent.get(f"/api/agent/sessions/{sid}")).json()
    assert session["status"] == "COMPLETED" and session["outcome"] == "resolved"
    charge = await db.payments.find_one({"transaction_ref": "TXN-30002"})
    assert charge["refunded_amount"] == charge["amount"]
    assert await db.payments.count_documents({"parent_payment_id": charge["_id"], "status": "processed"}) == 1
    detail = (await agent.get(f"/api/tickets/{ticket['_id']}")).json()
    assert detail["ticket"]["status"] == "resolved"

    events = (await agent.get(f"/api/agent/sessions/{sid}/executions")).json()["events"]
    types = {e["type"] for e in events}
    assert {"state_transition", "tool_completed", "approval_requested"} <= types

    # SSE replays the stored events and closes with `event: end` once the session is terminal.
    body = (await agent.get(f"/api/agent/sessions/{sid}/events")).text
    assert body.count("data: ") >= len(events) and "event: end" in body
    end = body.split("event: end\ndata: ")[1].split("\n")[0]
    assert json.loads(end)["status"] == "COMPLETED"


async def test_cancel_order_rejected_leaves_order(as_role, db, worker):
    agent, supervisor = await as_role("agent"), await as_role("supervisor")
    ticket = await ticket_by_subject(db, "Please cancel my order")
    sid = (await agent.post(f"/api/tickets/{ticket['_id']}/investigate")).json()["session_id"]
    await drain(worker)
    approval = next(a for a in (await supervisor.get("/api/approvals", params={"status": "pending"})).json()["items"]
                    if a["session_id"] == sid)
    assert approval["tool"] == "cancel_order"
    r = await supervisor.post(f"/api/approvals/{approval['id']}/reject", json={"reason": "customer called to keep it"})
    assert r.status_code == 200
    await drain(worker)
    assert (await db.orders.find_one({"order_number": "ORD-10015"}))["status"] == "processing"
    history = (await supervisor.get("/api/approvals", params={"status": "rejected"})).json()["items"]
    assert any(a["id"] == approval["id"] and a["decision_reason"] for a in history)


# ---------------------------------------------------------------- knowledge, tools, settings, analytics
async def test_knowledge_upload_and_search(as_role):
    admin = await as_role("admin")
    text = b"Warranty claims for espresso machines are handled within 14 days by the repair partner BrewFix."
    r = await admin.post("/api/knowledge/upload", files={"file": ("warranty.txt", text, "text/plain")},
                         data={"title": "Espresso warranty", "source_type": "product"})
    assert r.status_code == 201 and r.json()["document"]["chunk_count"] >= 1
    hits = (await admin.get("/api/knowledge/search", params={"q": "espresso machine warranty repair"})).json()["results"]
    top = hits[0]
    assert top["title"] == "Espresso warranty" and top["document_id"] and "score" in top and "BrewFix" in top["text"]
    big = await admin.post("/api/knowledge/upload", files={"file": ("x.exe", b"MZ\x00", "application/octet-stream")})
    assert big.status_code == 422  # unsupported file type is a business-rule error


async def test_tools_registry(as_role):
    tools = (await (await as_role("analyst")).get("/api/tools")).json()["items"]
    assert len(tools) == 23
    refund = next(t for t in tools if t["name"] == "initiate_refund")
    assert refund["permission"] == "sensitive" and refund["requires_approval"] and refund["input_schema"]["properties"]


async def test_settings_guardrails(as_role):
    admin = await as_role("admin")
    current = (await admin.get("/api/settings")).json()["settings"]
    unsafe = {**current, "tool_overrides": {"initiate_refund": {"requires_approval": False}}}
    r = await admin.put("/api/settings", json={"settings": unsafe, "expected_version": current["version"]})
    assert r.status_code == 422 and "always require human approval" in r.text
    changed = {**current, "limits": {**current["limits"], "max_iterations": 10}}
    ok = await admin.put("/api/settings", json={"settings": changed, "expected_version": current["version"]})
    assert ok.status_code == 200 and ok.json()["settings"]["limits"]["max_iterations"] == 10
    stale = await admin.put("/api/settings", json={"settings": changed, "expected_version": current["version"]})
    assert stale.status_code == 409


async def test_analytics_come_from_the_database(as_role, db):
    overview = (await (await as_role("analyst")).get("/api/analytics/overview")).json()
    assert overview["total_tickets"] == await db.tickets.count_documents({})
    assert overview["pending_approvals"] == await db.approval_requests.count_documents({"status": "pending"})


async def test_chaos_experiments_listed(as_role):
    items = (await (await as_role("admin")).get("/api/chaos/experiments")).json()["items"]
    assert len(items) == 10
