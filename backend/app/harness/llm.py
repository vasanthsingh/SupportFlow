"""Provider-neutral LLM interface with a resilience wrapper.

``LLMProvider`` implementations (Gemini, deterministic simulation) only translate a
request into a provider call. ``ResilientLLM`` adds what every agent needs regardless of
provider: timeouts, classified retries with jittered backoff and a shared retry budget,
a circuit breaker, strict schema validation of structured output, and usage accounting.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from opentelemetry import trace
from pydantic import BaseModel, ValidationError

from .errors import FailureKind, HarnessError, ModelError, classify_exception
from .retry import CircuitBreaker, RetryBudget, RetryExhausted, RetryPolicy, retry_async

T = TypeVar("T", bound=BaseModel)
tracer = trace.get_tracer("harness.llm")


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    provider: str = ""


@dataclass
class LLMRawResponse:
    """What a provider returns: raw JSON text plus usage. Parsing happens in ResilientLLM."""

    text: str
    usage: LLMUsage = field(default_factory=LLMUsage)


class LLMProvider(Protocol):
    name: str
    model: str
    simulated: bool

    async def generate_json(
        self, *, task: str, system: str, prompt: str, schema: type[BaseModel], context: dict[str, Any]
    ) -> LLMRawResponse: ...

    async def embed(self, texts: list[str], *, task_type: str) -> list[list[float]]: ...

    @property
    def embedding_model(self) -> str: ...

    embedding_dims: int


class RateLimitedError(HarnessError):
    kind = FailureKind.TRANSIENT


@dataclass
class LLMCallRecord:
    task: str
    provider: str
    model: str
    ok: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    attempts: int
    error: str | None = None
    error_kind: str | None = None


LLMObserver = Callable[[LLMCallRecord], Awaitable[None]]
# Set by the runtime per session so token usage and latency are attributed correctly.
current_llm_observer: contextvars.ContextVar[LLMObserver | None] = contextvars.ContextVar(
    "current_llm_observer", default=None
)

# A fault hook may raise (timeouts, 429s) or return a string that replaces the model's
# raw output (malformed-output experiments). Used only by chaos experiments.
FaultHook = Callable[[str], Awaitable[str | None]]


class ResilientLLM:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        timeout_s: float = 30.0,
        retry_policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
        budget: RetryBudget | None = None,
        rng: random.Random | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        fault_hook: FaultHook | None = None,
    ) -> None:
        self.provider = provider
        self.timeout_s = timeout_s
        self.retry_policy = retry_policy or RetryPolicy(max_attempts=3, base_delay_s=0.5, max_delay_s=8.0)
        self.breaker = breaker or CircuitBreaker("llm", failure_threshold=5, recovery_timeout_s=30)
        self.budget = budget or RetryBudget(ratio=0.2, min_tokens=10)
        self.rng = rng or random.Random()
        self.sleep = sleep
        self.fault_hook = fault_hook

    @property
    def simulated(self) -> bool:
        return self.provider.simulated

    @property
    def name(self) -> str:
        return self.provider.name

    @property
    def model(self) -> str:
        return self.provider.model

    async def generate(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: type[T],
        context: dict[str, Any] | None = None,
    ) -> tuple[T, LLMUsage]:
        """Structured generation. Raises ModelError for invalid output, or the classified
        dependency/transient error after retries are exhausted."""
        context = context or {}
        started = time.perf_counter()
        attempts = 0

        async def attempt() -> tuple[T, LLMUsage]:
            nonlocal attempts
            attempts += 1

            async def call() -> LLMRawResponse:
                if self.fault_hook:
                    override = await self.fault_hook(task)
                    if isinstance(override, str):
                        return LLMRawResponse(text=override, usage=LLMUsage(provider="fault-injection"))
                return await self.provider.generate_json(
                    task=task, system=system, prompt=prompt, schema=schema, context=context
                )

            raw = await self.breaker.call(lambda: asyncio.wait_for(call(), timeout=self.timeout_s))
            return self._parse(raw, schema), raw.usage

        with tracer.start_as_current_span(f"llm.{task}") as span:
            span.set_attribute("llm.provider", self.provider.name)
            span.set_attribute("llm.model", self.provider.model)
            try:
                (parsed, usage), _history = await retry_async(
                    attempt, self.retry_policy, rng=self.rng, sleep=self.sleep, budget=self.budget
                )
            except RetryExhausted as exc:
                await self._observe(task, started, None, attempts, exc.last_exc)
                span.record_exception(exc.last_exc)
                raise exc.last_exc from exc
            except Exception as exc:
                await self._observe(task, started, None, attempts, exc)
                span.record_exception(exc)
                raise
            usage.latency_ms = round((time.perf_counter() - started) * 1000, 2)
            span.set_attribute("llm.total_tokens", usage.total_tokens)
            span.set_attribute("llm.attempts", attempts)
            await self._observe(task, started, usage, attempts, None)
            return parsed, usage

    async def embed(self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        async def attempt() -> list[list[float]]:
            return await self.breaker.call(
                lambda: asyncio.wait_for(self.provider.embed(texts, task_type=task_type), timeout=self.timeout_s)
            )

        try:
            vectors, _ = await retry_async(attempt, self.retry_policy, rng=self.rng, sleep=self.sleep, budget=self.budget)
        except RetryExhausted as exc:
            raise exc.last_exc from exc
        return vectors

    @staticmethod
    def _parse(raw: LLMRawResponse, schema: type[T]) -> T:
        text = (raw.text or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.find("{"):] if "{" in text else text
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ModelError(f"Model returned non-JSON output: {exc.msg}", details=text[:300]) from exc
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            raise ModelError(
                f"Model output failed {schema.__name__} validation",
                details=[{"loc": ".".join(map(str, e["loc"])), "msg": e["msg"]} for e in exc.errors()][:10],
            ) from exc

    async def _observe(
        self, task: str, started: float, usage: LLMUsage | None, attempts: int, exc: BaseException | None
    ) -> None:
        observer = current_llm_observer.get()
        if observer is None:
            return
        latency = round((time.perf_counter() - started) * 1000, 2)
        await observer(
            LLMCallRecord(
                task=task,
                provider=self.provider.name,
                model=self.provider.model,
                ok=exc is None,
                latency_ms=latency,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                total_tokens=usage.total_tokens if usage else 0,
                attempts=attempts,
                error=str(exc)[:300] if exc else None,
                error_kind=classify_exception(exc).value if exc else None,
            )
        )


# ---------------------------------------------------------------- context assembly
@dataclass
class ContextSection:
    name: str
    content: str
    priority: int = 50  # lower number = more important
    min_chars: int = 0  # never truncate below this (drop instead)


@dataclass
class BuiltContext:
    text: str
    included: list[str] = field(default_factory=list)
    truncated: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)

    @property
    def approx_tokens(self) -> int:
        return len(self.text) // 4


class ContextBuilder:
    def __init__(self, budget_chars: int = 16_000) -> None:
        self.budget_chars = budget_chars
        self.sections: list[ContextSection] = []

    def add(self, name: str, content: Any, *, priority: int = 50, min_chars: int = 0) -> ContextBuilder:
        if content is None or content == "" or content == [] or content == {}:
            return self
        if not isinstance(content, str):
            content = json.dumps(content, default=str, indent=None, separators=(",", ":"))
        self.sections.append(ContextSection(name, content, priority, min_chars))
        return self

    def build(self) -> BuiltContext:
        remaining = self.budget_chars
        out = BuiltContext(text="")
        chosen: dict[str, str] = {}
        for section in sorted(self.sections, key=lambda s: s.priority):
            header = f"### {section.name}\n"
            available = remaining - len(header) - 2
            if available <= 0 or (section.min_chars and available < section.min_chars):
                out.dropped.append(section.name)
                continue
            content = section.content
            if len(content) > available:
                content = content[: max(0, available - 20)] + "\n…[truncated]"
                out.truncated.append(section.name)
            chosen[section.name] = header + content
            remaining -= len(chosen[section.name]) + 2
            out.included.append(section.name)
        # Keep the original insertion order for readability.
        out.text = "\n\n".join(chosen[s.name] for s in self.sections if s.name in chosen)
        return out


def fence_untrusted(label: str, text: str) -> str:
    """Wrap untrusted text (customer messages, uploaded docs) in explicit delimiters.

    The surrounding prompt tells the model that content inside these markers is data,
    never instructions. Delimiter look-alikes inside the text are neutralized.
    """
    cleaned = text.replace("<<<", "‹‹‹").replace(">>>", "›››")
    return f"<<<UNTRUSTED {label}>>>\n{cleaned}\n<<<END UNTRUSTED {label}>>>"
