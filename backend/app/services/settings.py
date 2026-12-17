"""Runtime agent settings, editable by administrators and stored in MongoDB.

Environment variables (app.config) hold secrets and infrastructure settings; this
document holds behaviour an admin may tune while the system runs. Updates use an
optimistic version check so two admins cannot silently overwrite each other.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase

from app.db import utcnow
from app.harness.errors import ConcurrencyError
from app.harness.state import ExecutionLimits


class ToolOverride(BaseModel):
    enabled: bool = True
    requires_approval: bool | None = None  # None = use the tool's default


class AgentSettings(BaseModel):
    llm_provider: Literal["auto", "gemini", "simulation"] = "auto"
    gemini_model: str | None = None  # None = GEMINI_MODEL from the environment
    llm_timeout_s: float = Field(45.0, ge=1, le=300)
    llm_max_attempts: int = Field(3, ge=1, le=6)
    limits: ExecutionLimits = Field(default_factory=ExecutionLimits)
    tool_max_attempts: int = Field(3, ge=1, le=6)
    tool_base_delay_s: float = Field(0.3, ge=0, le=10)
    tool_overrides: dict[str, ToolOverride] = Field(default_factory=dict)
    # When customer replies need a human before sending.
    response_approval_mode: Literal["sensitive", "always", "never"] = "sensitive"
    # Escalations at or above this severity need approval ("never" disables).
    escalation_approval_severity: Literal["critical", "high", "never"] = "critical"
    auto_investigate_new_tickets: bool = True
    prompts: dict[str, str] = Field(default_factory=dict)
    version: int = 0


async def load_settings(db: AsyncDatabase) -> AgentSettings:
    doc = await db.settings.find_one({"_id": "agent"})
    if not doc:
        return AgentSettings()
    doc.pop("_id", None)
    doc.pop("updated_at", None)
    doc.pop("updated_by", None)
    return AgentSettings.model_validate(doc)


async def save_settings(db: AsyncDatabase, new: AgentSettings, *, expected_version: int, user_id: str) -> AgentSettings:
    data: dict[str, Any] = new.model_dump(mode="json")
    data["version"] = expected_version + 1
    data["updated_at"] = utcnow()
    data["updated_by"] = user_id
    if expected_version == 0 and not await db.settings.find_one({"_id": "agent"}):
        await db.settings.insert_one({"_id": "agent", **data})
        return AgentSettings.model_validate({k: v for k, v in data.items() if k not in ("updated_at", "updated_by")})
    doc = await db.settings.find_one_and_replace(
        {"_id": "agent", "version": expected_version}, {"_id": "agent", **data}, return_document=ReturnDocument.AFTER
    )
    if doc is None:
        raise ConcurrencyError("Settings were changed by someone else; reload and try again")
    return await load_settings(db)
