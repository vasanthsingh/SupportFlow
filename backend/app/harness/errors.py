"""Failure taxonomy used by the harness to decide what is safe to retry."""

from __future__ import annotations

import asyncio
from enum import StrEnum
from typing import Any

from pydantic import ValidationError


class FailureKind(StrEnum):
    TRANSIENT = "transient"
    PERMANENT = "permanent"
    AUTHENTICATION = "authentication"
    AUTHORIZATION = "authorization"
    VALIDATION = "validation"
    DEPENDENCY = "dependency"
    MODEL = "model"
    BUSINESS_RULE = "business_rule"


# Only these kinds are ever retried automatically, and only for operations that are
# safe to repeat (see ToolExecutor). Everything else needs a different decision.
RETRYABLE_KINDS: frozenset[FailureKind] = frozenset(
    {FailureKind.TRANSIENT, FailureKind.DEPENDENCY}
)


class HarnessError(Exception):
    """Base error carrying a failure classification."""

    kind: FailureKind = FailureKind.PERMANENT

    def __init__(self, message: str, *, kind: FailureKind | None = None, details: Any = None):
        super().__init__(message)
        if kind is not None:
            self.kind = kind
        self.details = details

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS


class TransientError(HarnessError):
    kind = FailureKind.TRANSIENT


class DependencyError(HarnessError):
    kind = FailureKind.DEPENDENCY


class ToolValidationError(HarnessError):
    kind = FailureKind.VALIDATION


class AuthorizationError(HarnessError):
    kind = FailureKind.AUTHORIZATION


class AuthenticationError(HarnessError):
    kind = FailureKind.AUTHENTICATION


class BusinessRuleError(HarnessError):
    kind = FailureKind.BUSINESS_RULE


class ModelError(HarnessError):
    kind = FailureKind.MODEL


class NotFoundError(HarnessError):
    """A requested entity does not exist. Permanent: retrying will not create it."""

    kind = FailureKind.PERMANENT


class UnknownToolError(ToolValidationError):
    pass


class ExecutionLimitExceeded(HarnessError):
    kind = FailureKind.BUSINESS_RULE


class ConcurrencyError(HarnessError):
    """Optimistic concurrency check failed (state was modified elsewhere)."""

    kind = FailureKind.TRANSIENT


class WorkerCrash(BaseException):  # noqa: N818 - intentionally a BaseException
    """Simulates an abrupt process death (used only by chaos experiments).

    Derives from BaseException so that normal ``except Exception`` handlers do not
    catch it: like a real crash, no cleanup code gets to run.
    """


def classify_exception(exc: BaseException) -> FailureKind:
    """Map any exception to a FailureKind."""
    if isinstance(exc, HarnessError):
        return exc.kind
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return FailureKind.TRANSIENT
    if isinstance(exc, ValidationError):
        return FailureKind.VALIDATION
    if isinstance(exc, (ConnectionError, OSError)):
        return FailureKind.DEPENDENCY
    # pymongo errors are classified without importing pymongo at module level so
    # the harness stays free of database dependencies.
    name = type(exc).__name__
    if name in {
        "ServerSelectionTimeoutError",
        "AutoReconnect",
        "NetworkTimeout",
        "ConnectionFailure",
        "ConnectionError",
        "ExecutionTimeout",
    }:
        return FailureKind.DEPENDENCY
    return FailureKind.PERMANENT


def error_payload(exc: BaseException) -> dict[str, Any]:
    kind = classify_exception(exc)
    return {"kind": kind.value, "type": type(exc).__name__, "message": str(exc)[:500]}
