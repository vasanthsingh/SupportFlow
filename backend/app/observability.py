"""Structured logging and OpenTelemetry tracing.

Logs are JSON lines with PII/secrets redacted. Traces: the harness creates spans for the
agent session, planning, every LLM call and every tool call (with attempts). Spans are
exported over OTLP/HTTP when OTEL_EXPORTER_OTLP_ENDPOINT is set (e.g. to Jaeger), or to
the console with OTEL_CONSOLE_EXPORTER=true. Each session stores its trace id.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from app.config import Settings
from app.security import redact, redact_text

_STANDARD = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": redact_text(record.getMessage()),
        }
        extra = {k: v for k, v in record.__dict__.items() if k not in _STANDARD}
        if extra:
            payload.update(redact(extra))
        span = trace.get_current_span().get_span_context()
        if span.is_valid:
            payload["trace_id"] = format(span.trace_id, "032x")
        if record.exc_info:
            payload["exc"] = redact_text(self.formatException(record.exc_info))[-2000:]
        return json.dumps(payload, default=str)


def setup_logging(env: Settings) -> None:
    handler = logging.StreamHandler(sys.stdout)
    if env.log_format == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(env.log_level.upper())
    for noisy in ("pymongo", "httpx", "httpcore", "google_genai", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_configured = False


def setup_tracing(env: Settings, service_suffix: str = "api") -> None:
    global _configured
    if _configured:
        return
    provider = TracerProvider(resource=Resource.create({"service.name": f"{env.otel_service_name}-{service_suffix}",
                                                        "deployment.environment": env.environment}))
    if env.otel_exporter_otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=env.otel_exporter_otlp_endpoint.rstrip("/") + "/v1/traces")))
    if env.otel_console_exporter:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _configured = True
