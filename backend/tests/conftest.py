"""Shared fixtures for the API tests: an isolated, freshly seeded MongoDB database (never the dev data)."""

from __future__ import annotations

import os

import httpx
import pytest
import pytest_asyncio

from app.config import Settings
from app.db import initialize_database, make_client, mongo
from app.main import create_app
from app.security import create_token
from app.worker import Worker

TEST_DB = os.environ.get("TEST_MONGODB_DB", "supportflow_test")


@pytest.fixture(scope="session")
def env() -> Settings:
    # Tests always use a local MongoDB (override with TEST_MONGODB_URI), never the URI in .env (e.g. Atlas).
    return Settings(environment="test", mongodb_uri=os.environ.get("TEST_MONGODB_URI", "mongodb://localhost:27017"),
                    mongodb_db=TEST_DB, llm_provider="simulation", vector_search_backend="local", embedded_worker=False,
                    chaos_enabled=True, rate_limit_per_minute=10_000)


@pytest_asyncio.fixture(scope="module", loop_scope="session")
async def db(env: Settings):
    """A fresh seeded database per test module, bound as the app's database."""
    from app.agent.support_agent import AgentFactory
    from app.seed import seed
    from app.services.settings import AgentSettings

    client = make_client(env.mongodb_uri, env.mongodb_timeout_ms)
    database = client[TEST_DB]
    await initialize_database(database)
    await seed(database, AgentFactory(env).llm(AgentSettings()), reset=True)
    mongo.use(client, database)
    yield database
    await client.drop_database(TEST_DB)
    await client.close()
    mongo.client = None


@pytest.fixture(scope="module")
def app(env: Settings, db):
    return create_app(env)


@pytest.fixture(scope="module")
def worker(app, db, env: Settings) -> Worker:
    return Worker(db, env, app.state.factory, worker_id="test-worker")


@pytest_asyncio.fixture(loop_scope="session")
async def as_role(app, db):
    """``client = await as_role("agent")`` -> an httpx client authenticated with a bearer token."""
    clients: list[httpx.AsyncClient] = []

    async def make(role: str) -> httpx.AsyncClient:
        user = await db.users.find_one({"role": role})
        c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                              headers={"Authorization": f"Bearer {create_token(str(user['_id']), role)}"})
        clients.append(c)
        return c

    yield make
    for c in clients:
        await c.aclose()


async def drain(worker: Worker) -> int:
    """Process queued jobs until none are left (what the background worker does)."""
    n = 0
    while (job := await worker.queue.claim(worker.worker_id)) is not None:
        await worker.process(job)
        n += 1
    return n
