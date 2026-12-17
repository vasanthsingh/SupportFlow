"""Dynamic tool registry.

A tool is a typed, validated, permissioned unit of work. The model never calls code
directly: it can only *name* a registered tool and supply arguments, which are
validated against the tool's Pydantic input model before anything runs.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ToolValidationError, UnknownToolError
from .retry import NO_RETRY, RetryPolicy


class PermissionLevel(StrEnum):
    READ = "read"  # reads data, no side effects
    WRITE = "write"  # internal side effects (ticket notes, drafts, classification)
    SENSITIVE = "sensitive"  # money, customer data, outbound communication


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Idempotency(StrEnum):
    NOT_APPLICABLE = "not_applicable"  # read-only
    NATURAL = "natural"  # repeating has the same effect (e.g. set status=X)
    KEY_REQUIRED = "key_required"  # must run with an idempotency key


class Fact(BaseModel):
    """A piece of information verified by a tool result.

    ``source_tool`` and ``source_call_id`` are filled in by the executor, never by the
    tool or the model, so facts can always be traced back to an actual tool execution.
    """

    key: str
    value: Any
    description: str = ""
    source_tool: str | None = None
    source_call_id: str | None = None


class ToolResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    ok: bool = True
    data: dict[str, Any] = Field(default_factory=dict)
    facts: list[Fact] = Field(default_factory=list)
    # True only when the side effect was read back and confirmed.
    verified: bool | None = None
    summary: str = ""
    error: str | None = None
    error_kind: str | None = None

    @classmethod
    def failure(cls, message: str, kind: str, data: dict | None = None) -> ToolResult:
        return cls(ok=False, error=message, error_kind=kind, data=data or {}, summary=message)


@dataclass
class ToolContext:
    """Everything a tool handler may use. Handlers get services, not raw DB access."""

    session_id: str
    tool_call_id: str
    step_id: str
    actor: Any
    scope: dict[str, Any]
    services: Any
    idempotency_key: str | None = None
    approval_id: str | None = None
    state_view: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[Any, ToolContext], Awaitable[ToolResult]]
Verifier = Callable[[Any, ToolContext], Awaitable[ToolResult | None]]


@dataclass
class ToolStats:
    calls: int = 0
    successes: int = 0
    failures: int = 0
    retries: int = 0
    timeouts: int = 0
    total_duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        avg = self.total_duration_ms / self.calls if self.calls else 0.0
        return {
            "calls": self.calls,
            "successes": self.successes,
            "failures": self.failures,
            "retries": self.retries,
            "timeouts": self.timeouts,
            "avg_duration_ms": round(avg, 2),
            "success_rate": round(self.successes / self.calls, 4) if self.calls else None,
        }


@dataclass
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Handler
    permission: PermissionLevel = PermissionLevel.READ
    risk: RiskLevel = RiskLevel.LOW
    timeout_s: float = 10.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    idempotency: Idempotency = Idempotency.NOT_APPLICABLE
    requires_approval: bool = False
    category: str = "general"
    # Optional read-back used after a crash to learn whether a side effect happened.
    verifier: Verifier | None = None
    enabled: bool = True
    version: str = "1.0"
    stats: ToolStats = field(default_factory=ToolStats)

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f"Tool name '{self.name}' must be a valid identifier")
        if self.permission == PermissionLevel.READ:
            self.idempotency = Idempotency.NOT_APPLICABLE
        if self.idempotency == Idempotency.KEY_REQUIRED and self.retry_policy.max_attempts > 1:
            # Irreversible operations are never blindly retried.
            self.retry_policy = NO_RETRY

    @property
    def read_only(self) -> bool:
        return self.permission == PermissionLevel.READ

    def input_schema(self) -> dict[str, Any]:
        return self.input_model.model_json_schema()

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "input_schema": self.input_schema(),
            "permission": self.permission.value,
            "risk": self.risk.value,
            "timeout_s": self.timeout_s,
            "retry_policy": self.retry_policy.to_dict(),
            "idempotency": self.idempotency.value,
            "requires_approval": self.requires_approval,
            "read_only": self.read_only,
            "enabled": self.enabled,
            "version": self.version,
            "has_verifier": self.verifier is not None,
        }

    def catalog_entry(self) -> dict[str, Any]:
        """Compact description given to the model when it selects tools."""
        props = self.input_schema().get("properties", {})
        return {
            "name": self.name,
            "description": self.description,
            "arguments": {k: v.get("description", v.get("type", "")) for k, v in props.items()},
            "required": self.input_schema().get("required", []),
            "side_effects": not self.read_only,
            "requires_approval": self.requires_approval,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec
        return spec

    def tool(self, **kwargs: Any) -> Callable[[Handler], Handler]:
        """Decorator form: ``@registry.tool(name=..., description=..., input_model=...)``."""

        def decorator(fn: Handler) -> Handler:
            self.register(ToolSpec(handler=fn, **kwargs))
            return fn

        return decorator

    def discover(self, package: str, *args: Any) -> list[str]:
        """Import every module in ``package`` exposing ``register_tools(registry, ...)``."""
        found: list[str] = []
        pkg = importlib.import_module(package)
        for mod in pkgutil.iter_modules(pkg.__path__):
            module = importlib.import_module(f"{package}.{mod.name}")
            register = getattr(module, "register_tools", None)
            if callable(register):
                before = set(self._tools)
                register(self, *args)
                found.extend(sorted(set(self._tools) - before))
        return found

    def get(self, name: str) -> ToolSpec:
        spec = self._tools.get(name)
        if spec is None:
            raise UnknownToolError(f"Tool '{name}' is not registered")
        return spec

    def has(self, name: str) -> bool:
        return name in self._tools

    def names(self, *, enabled_only: bool = True) -> list[str]:
        return [n for n, s in self._tools.items() if s.enabled or not enabled_only]

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def catalog(self, allowed: set[str] | None = None) -> list[dict[str, Any]]:
        return [
            s.catalog_entry()
            for s in self._tools.values()
            if s.enabled and (allowed is None or s.name in allowed)
        ]

    def validate_args(self, name: str, args: dict[str, Any]) -> BaseModel:
        spec = self.get(name)
        if not spec.enabled:
            raise ToolValidationError(f"Tool '{name}' is disabled")
        try:
            return spec.input_model.model_validate(args)
        except ValidationError as exc:
            errors = [
                {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]} for e in exc.errors()
            ]
            raise ToolValidationError(f"Invalid arguments for '{name}'", details=errors) from exc
