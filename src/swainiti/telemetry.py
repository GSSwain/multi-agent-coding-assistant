"""Local OpenTelemetry tracing setup using ADK 2's built-in SqliteSpanExporter."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from swainiti import swainiti_config as config
from swainiti.security.redaction import redact_secrets

TRACE_DB_ENV = "SWAINITI_TRACE_DB"
TELEMETRY_ENABLED_ENV = "SWAINITI_TELEMETRY_ENABLED"


class _SwitchableSqliteSpanExporter(SpanExporter):
    """Single global exporter that routes spans to the currently active workspace traces.db."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._db_path: Optional[str] = None
        self._delegate: Optional[SpanExporter] = None

    def set_db_path(self, db_path: Optional[str]) -> None:
        with self._lock:
            if db_path == self._db_path:
                return
            if self._delegate is not None:
                try:
                    self._delegate.shutdown()
                except Exception:
                    pass
                self._delegate = None
            self._db_path = db_path
            if db_path:
                from google.adk.telemetry.sqlite_span_exporter import SqliteSpanExporter

                os.makedirs(os.path.dirname(db_path), exist_ok=True)
                self._delegate = SqliteSpanExporter(db_path=db_path)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            if self._delegate is None or not self._db_path:
                return SpanExportResult.SUCCESS
            if not os.path.isdir(os.path.dirname(self._db_path)):
                return SpanExportResult.SUCCESS
            try:
                return self._delegate.export(spans)
            except Exception:
                return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self.set_db_path(None)


_EXPORTER = _SwitchableSqliteSpanExporter()
_PROVIDER_CONFIGURED = False
_PROVIDER_LOCK = threading.Lock()


def is_telemetry_enabled() -> bool:
    raw = os.environ.get(TELEMETRY_ENABLED_ENV, "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def resolve_trace_db_path(repo_path: str, db_path: Optional[str] = None) -> str:
    explicit = db_path or os.environ.get(TRACE_DB_ENV, "").strip()
    if explicit:
        return os.path.abspath(explicit)
    return os.path.join(os.path.abspath(repo_path), ".swainiti", "traces.db")


def configure_local_telemetry(
    repo_path: str = ".",
    db_path: Optional[str] = None,
) -> Optional[str]:
    """Attach/retarget ADK's SqliteSpanExporter on the OpenTelemetry TracerProvider.

    Returns the SQLite trace DB path if configured, or ``None`` if disabled or read-only.
    """
    global _PROVIDER_CONFIGURED
    if not is_telemetry_enabled() or config.SANDBOX_READ_ONLY:
        _EXPORTER.set_db_path(None)
        return None

    target_path = resolve_trace_db_path(repo_path, db_path=db_path)
    try:
        _EXPORTER.set_db_path(target_path)
        with _PROVIDER_LOCK:
            if not _PROVIDER_CONFIGURED:
                processor = SimpleSpanProcessor(_EXPORTER)
                current = trace.get_tracer_provider()
                if isinstance(current, TracerProvider):
                    current.add_span_processor(processor)
                else:
                    provider = TracerProvider(
                        resource=Resource.create({"service.name": "swainiti-adk2"})
                    )
                    provider.add_span_processor(processor)
                    trace.set_tracer_provider(provider)
                _PROVIDER_CONFIGURED = True
        return target_path
    except Exception:
        return None


def close_local_telemetry() -> None:
    """Close the active SQLite span exporter connection (required on Windows before cleanup)."""
    _EXPORTER.set_db_path(None)


def get_tracer() -> trace.Tracer:
    return trace.get_tracer("swainiti.adk_workflow")


@contextmanager
def trace_node_span(
    span_name: str,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[trace.Span]:
    """Context manager recording an OpenTelemetry span for a Swainiti workflow node."""
    tracer = get_tracer()
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is None:
                    continue
                if isinstance(value, str):
                    safe_val, _ = redact_secrets(value)
                    span.set_attribute(key, safe_val)
                elif isinstance(value, (bool, int, float)):
                    span.set_attribute(key, value)
                else:
                    safe_val, _ = redact_secrets(str(value))
                    span.set_attribute(key, safe_val)
        yield span


def record_usage_on_current_span(
    *,
    agent: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    total_tokens: int = 0,
    usage_source: str = "estimated",
    duration_seconds: Optional[float] = None,
    model_backend: Optional[str] = None,
) -> None:
    """Attach token usage attributes onto the currently active OpenTelemetry span (no-op if inactive)."""
    span = trace.get_current_span()
    if span is None or not span.is_recording():
        return
    try:
        span.set_attribute("swainiti.last_agent", str(agent))
        span.set_attribute("gen_ai.request.model", str(model))
        if model_backend:
            span.set_attribute("swainiti.model_backend", str(model_backend))
        span.set_attribute("gen_ai.usage.input_tokens", int(input_tokens))
        span.set_attribute("gen_ai.usage.output_tokens", int(output_tokens))
        span.set_attribute("swainiti.usage.thinking_tokens", int(thinking_tokens))
        span.set_attribute(
            "swainiti.usage.total_tokens",
            int(total_tokens or (input_tokens + output_tokens + thinking_tokens)),
        )
        span.set_attribute("swainiti.usage.source", str(usage_source))
        if duration_seconds is not None:
            span.set_attribute("swainiti.model.duration_seconds", round(float(duration_seconds), 3))
    except Exception:
        pass
