"""Tool-level authorization and approval decisions.

Both decisions are made by application code from configuration and verified facts.
Nothing the model outputs can grant a permission or waive an approval: the model only
proposes a tool name and arguments, and these checks run afterwards.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from .errors import AuthorizationError
from .registry import PermissionLevel, RiskLevel, ToolSpec


class ActorKind(StrEnum):
    AGENT = "agent"
    HUMAN = "human"
    SYSTEM = "system"


@dataclass(frozen=True)
class Actor:
    id: str
    kind: ActorKind
    roles: frozenset[str] = frozenset()
    display_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind.value, "roles": sorted(self.roles), "name": self.display_name}


@dataclass
class ToolPermissionPolicy:
    """Which roles may invoke which permission levels, plus per-tool overrides.

    ``role_levels``: role -> permission levels the role may invoke.
    ``tool_overrides``: tool -> {"enabled": bool, "allowed_roles": [...]}
    """

    role_levels: dict[str, set[PermissionLevel]] = field(default_factory=dict)
    tool_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def check(self, actor: Actor, spec: ToolSpec) -> None:
        override = self.tool_overrides.get(spec.name, {})
        if override.get("enabled") is False or not spec.enabled:
            raise AuthorizationError(f"Tool '{spec.name}' is disabled by policy")
        allowed_roles = override.get("allowed_roles")
        if allowed_roles is not None and not (set(allowed_roles) & actor.roles):
            raise AuthorizationError(
                f"Actor '{actor.id}' lacks a role permitted to call '{spec.name}'"
            )
        levels: set[PermissionLevel] = set()
        for role in actor.roles:
            levels |= self.role_levels.get(role, set())
        if spec.permission not in levels:
            raise AuthorizationError(
                f"Actor '{actor.id}' is not permitted to invoke {spec.permission.value} tool '{spec.name}'"
            )


@dataclass(frozen=True)
class ApprovalDecisionRequirement:
    required: bool
    reason: str = ""
    risk: RiskLevel = RiskLevel.LOW


# A rule inspects (spec, validated args, state view) and may require approval.
ApprovalRule = Callable[[ToolSpec, Any, dict[str, Any]], ApprovalDecisionRequirement | None]


@dataclass
class ApprovalPolicy:
    """Decides whether a tool invocation needs a human decision.

    Evaluation order: tool-level setting ``requires_approval`` -> configuration
    overrides -> custom rules. Any rule requiring approval wins; nothing can turn a
    tool-level requirement off except an explicit configuration override, and the
    configuration is only writable by administrators.
    """

    overrides: dict[str, bool] = field(default_factory=dict)
    rules: list[ApprovalRule] = field(default_factory=list)

    def evaluate(self, spec: ToolSpec, args: Any, state_view: dict[str, Any]) -> ApprovalDecisionRequirement:
        required = self.overrides.get(spec.name, spec.requires_approval)
        if required:
            return ApprovalDecisionRequirement(
                True, f"'{spec.name}' is configured to require human approval", spec.risk
            )
        for rule in self.rules:
            decision = rule(spec, args, state_view)
            if decision and decision.required:
                return decision
        if spec.permission == PermissionLevel.SENSITIVE and spec.risk in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            return ApprovalDecisionRequirement(True, "High-risk sensitive operation", spec.risk)
        return ApprovalDecisionRequirement(False)


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


@dataclass
class ApprovalDecision:
    approval_id: str
    status: ApprovalStatus
    decided_by: str | None = None
    reason: str | None = None


class ApprovalGate(Protocol):
    """Persists approval requests and reads decisions. Implemented by the application."""

    async def request(
        self,
        *,
        session_id: str,
        step_id: str,
        tool_call_id: str,
        spec: ToolSpec,
        args: dict[str, Any],
        requirement: ApprovalDecisionRequirement,
        state_view: dict[str, Any],
    ) -> str: ...

    async def get_decision(self, approval_id: str) -> ApprovalDecision: ...

    async def mark_executed(self, approval_id: str, tool_call_id: str, ok: bool) -> None: ...


ApprovalHook = Callable[..., Awaitable[None]]
