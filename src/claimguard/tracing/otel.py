"""OpenTelemetry setup and the span helpers the graph, LLM layer and tools use.

Spans are for looking at a run in Jaeger; the `steps` and `llm_calls` tables
remain what a run is audited and replayed from (ADR-0008). So tracing is
best-effort by design: with no OTLP endpoint configured, spans are still
created (so every run gets a real trace id on its row) but nothing is
exported, and nothing here can fail a run.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import FastAPI
from opentelemetry import propagate, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode

log = logging.getLogger(__name__)

TRACER_NAME = "claimguard"


def configure_tracing(service_name: str, otlp_endpoint: str | None) -> None:
    """Install the process's tracer provider, once.

    If a provider is already installed (a second app in the same process, or
    a test's in-memory provider), it is left alone: OpenTelemetry allows one
    global provider per process.
    """
    if isinstance(trace.get_tracer_provider(), TracerProvider):
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=f"{otlp_endpoint.rstrip('/')}/v1/traces")
        provider.add_span_processor(BatchSpanProcessor(exporter))
        log.info("exporting traces to %s as %s", otlp_endpoint, service_name)
    trace.set_tracer_provider(provider)


def flush_tracing() -> None:
    """Export what's buffered; called at shutdown so the last run's spans aren't lost."""
    provider = trace.get_tracer_provider()
    if isinstance(provider, TracerProvider):
        provider.force_flush(timeout_millis=5000)


def instrument_app(app: FastAPI) -> None:
    """Server spans for every request except health checks (they'd flood Jaeger),
    without the per-message ASGI `send`/`receive` spans beneath each one."""
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(
        app, excluded_urls="healthz", exclude_spans=["send", "receive"]
    )


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def inject_trace_headers(headers: dict[str, str]) -> dict[str, str]:
    """Add W3C `traceparent` for the current span, so the callee joins the trace."""
    propagate.inject(headers)
    return headers


def mark_error(span: Span, exc: BaseException) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"[:200]))


@contextmanager
def tool_span(operation: str, **attributes: str) -> Iterator[Span]:
    """One call to the claims system: `tool.claims_system.<operation>`."""
    with tracer().start_as_current_span(
        f"tool.claims_system.{operation}", kind=trace.SpanKind.CLIENT, attributes=attributes
    ) as span:
        yield span


def trace_id_hex(span: Span) -> str:
    return format(span.get_span_context().trace_id, "032x")


def span_id_hex(span: Span) -> str:
    return format(span.get_span_context().span_id, "016x")
