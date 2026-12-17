"""REST API routers: auth, tickets (+ agent sessions & approvals), platform (tools, knowledge,
analytics, users, settings, audit, chaos, evaluations)."""

from __future__ import annotations

from typing import Any

from fastapi import Query, Request

from app.agent.support_agent import AgentFactory
from app.db import get_db
from app.services.settings import AgentSettings, load_settings
from app.worker import JobQueue


def factory(request: Request) -> AgentFactory:
    return request.app.state.factory


def queue(request: Request) -> JobQueue:
    env = request.app.state.env
    return JobQueue(get_db(), lease_s=env.job_lease_seconds, max_attempts=env.job_max_attempts)


async def agent_settings() -> AgentSettings:
    return await load_settings(get_db())


class Page:
    def __init__(self, page: int = Query(1, ge=1, le=10_000), page_size: int = Query(25, ge=1, le=100)) -> None:
        self.page = page
        self.page_size = page_size

    @property
    def skip(self) -> int:
        return (self.page - 1) * self.page_size

    def wrap(self, items: list[Any], total: int) -> dict[str, Any]:
        return {"items": items, "total": total, "page": self.page, "page_size": self.page_size,
                "pages": max(1, -(-total // self.page_size))}
