"""OpenTelemetry setup: spans are written as JSON lines to data/traces.jsonl (no external backend)."""
import json
import os
import threading

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor, SpanExporter, SpanExportResult

from common import DATA


class JsonlSpanExporter(SpanExporter):
    def __init__(self, path):
        self.path, self._lock = path, threading.Lock()

    def export(self, spans):
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps({
                    "trace_id": format(s.context.trace_id, "032x"), "span_id": format(s.context.span_id, "016x"),
                    "parent_id": format(s.parent.span_id, "016x") if s.parent else None, "name": s.name,
                    "duration_ms": round((s.end_time - s.start_time) / 1e6, 2), "attributes": dict(s.attributes or {}),
                    "status": s.status.status_code.name,
                }) + "\n")
        return SpanExportResult.SUCCESS


_done = False


def setup_tracing(path=None):
    global _done
    if _done:
        return
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(path or DATA / "traces.jsonl")))
    if os.environ.get("OTEL_CONSOLE") == "1":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    _done = True
