"""Reliability primitives: retry policies (exponential backoff + full jitter),
a retry budget against retry storms, and a circuit breaker.

Retry decisions combine three checks:
1. the failure kind must be retryable (transient/dependency),
2. the attempt count must be below ``max_attempts``,
3. an optional shared ``RetryBudget`` must have tokens left. The budget caps
   retries as a fraction of first attempts so that a failing dependency does not
   trigger a retry storm across many concurrent callers.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeVar

from .errors import RETRYABLE_KINDS, DependencyError, FailureKind, classify_exception

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.2
    max_delay_s: float = 5.0
    multiplier: float = 2.0
    retry_on: frozenset[FailureKind] = RETRYABLE_KINDS

    def backoff_cap(self, attempt: int) -> float:
        """Upper bound of the delay before attempt ``attempt + 1`` (attempt starts at 1)."""
        return min(self.max_delay_s, self.base_delay_s * (self.multiplier ** (attempt - 1)))

    def delay(self, attempt: int, rng: random.Random) -> float:
        """Full jitter: uniform in [0, cap]. Spreads synchronized retries apart."""
        return rng.uniform(0, self.backoff_cap(attempt))

    def should_retry(self, kind: FailureKind, attempt: int) -> bool:
        return kind in self.retry_on and attempt < self.max_attempts

    def to_dict(self) -> dict:
        return {
            "max_attempts": self.max_attempts,
            "base_delay_s": self.base_delay_s,
            "max_delay_s": self.max_delay_s,
            "multiplier": self.multiplier,
            "retry_on": sorted(k.value for k in self.retry_on),
        }


NO_RETRY = RetryPolicy(max_attempts=1)


@dataclass
class RetryBudget:
    """Token bucket: each first attempt deposits ``ratio`` tokens, each retry costs one.

    ``min_tokens`` allows a few retries even at low traffic.
    """

    ratio: float = 0.2
    min_tokens: float = 10.0
    max_tokens: float = 100.0
    _tokens: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._tokens = self.min_tokens

    def record_attempt(self) -> None:
        self._tokens = min(self.max_tokens, self._tokens + self.ratio)

    def try_spend(self) -> bool:
        if self._tokens >= 1.0:
            self._tokens -= 1.0
            return True
        return False

    @property
    def tokens(self) -> float:
        return self._tokens


@dataclass
class AttemptRecord:
    attempt: int
    error_kind: str | None
    error: str | None
    delay_s: float
    at: float


class RetryExhausted(Exception):
    def __init__(self, last_exc: BaseException, attempts: list[AttemptRecord]):
        super().__init__(str(last_exc))
        self.last_exc = last_exc
        self.attempts = attempts


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    rng: random.Random | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    budget: RetryBudget | None = None,
    on_retry: Callable[[AttemptRecord], Awaitable[None] | None] | None = None,
    classify: Callable[[BaseException], FailureKind] = classify_exception,
) -> tuple[T, list[AttemptRecord]]:
    """Run ``fn`` with retries. Returns (result, attempt history).

    Raises the original exception (not wrapped) when the failure is not retryable, or
    ``RetryExhausted`` carrying the history when attempts or budget ran out after at
    least one retry.
    """
    rng = rng or random.Random()
    history: list[AttemptRecord] = []
    attempt = 0
    if budget:
        budget.record_attempt()
    while True:
        attempt += 1
        try:
            result = await fn()
            return result, history
        except Exception as exc:  # noqa: BLE001 - classification decides
            kind = classify(exc)
            can_retry = policy.should_retry(kind, attempt)
            if can_retry and budget is not None and not budget.try_spend():
                can_retry = False
            delay = policy.delay(attempt, rng) if can_retry else 0.0
            record = AttemptRecord(
                attempt=attempt, error_kind=kind.value, error=str(exc)[:300], delay_s=delay, at=time.time()
            )
            history.append(record)
            if not can_retry:
                if attempt > 1:
                    raise RetryExhausted(exc, history) from exc
                raise
            if on_retry:
                maybe = on_retry(record)
                if asyncio.iscoroutine(maybe):
                    await maybe
            await sleep(delay)


# ---------------------------------------------------------------- circuit breaker
T = TypeVar("T")


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(DependencyError):
    """Raised immediately while the breaker is open; the dependency is not called."""


class CircuitBreaker:
    """Opens after ``failure_threshold`` consecutive dependency failures.

    Only failures that indicate an unhealthy dependency (transient/dependency kinds)
    count. Validation or business-rule failures say nothing about dependency health.
    """

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        half_open_max_calls: int = 1,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.half_open_max_calls = half_open_max_calls
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._half_open_in_flight = 0
        self._lock = asyncio.Lock()
        self.total_rejections = 0
        self.times_opened = 0

    @property
    def state(self) -> BreakerState:
        if self._state == BreakerState.OPEN and self._clock() - self._opened_at >= self.recovery_timeout_s:
            return BreakerState.HALF_OPEN
        return self._state

    async def _before_call(self) -> None:
        async with self._lock:
            state = self.state
            if state == BreakerState.OPEN:
                self.total_rejections += 1
                raise CircuitOpenError(f"Circuit '{self.name}' is open")
            if state == BreakerState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    self.total_rejections += 1
                    raise CircuitOpenError(f"Circuit '{self.name}' is half-open (probe in flight)")
                self._state = BreakerState.HALF_OPEN
                self._half_open_in_flight += 1

    async def _on_success(self) -> None:
        async with self._lock:
            self._consecutive_failures = 0
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._state = BreakerState.CLOSED

    async def _on_failure(self, exc: BaseException) -> None:
        async with self._lock:
            was_half_open = self._state == BreakerState.HALF_OPEN
            self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            if classify_exception(exc) not in RETRYABLE_KINDS:
                if was_half_open:
                    self._state = BreakerState.CLOSED
                return
            self._consecutive_failures += 1
            if was_half_open or self._consecutive_failures >= self.failure_threshold:
                if self._state != BreakerState.OPEN:
                    self.times_opened += 1
                self._state = BreakerState.OPEN
                self._opened_at = self._clock()

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        await self._before_call()
        try:
            result = await fn()
        except Exception as exc:
            await self._on_failure(exc)
            raise
        await self._on_success()
        return result

    def snapshot(self) -> dict:
        return {
            "name": self.name,
            "state": self.state.value,
            "consecutive_failures": self._consecutive_failures,
            "times_opened": self.times_opened,
            "total_rejections": self.total_rejections,
        }

    def reset(self) -> None:
        self._state = BreakerState.CLOSED
        self._consecutive_failures = 0
        self._half_open_in_flight = 0
