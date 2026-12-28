"""OpenTelemetry GenAI (gen_ai.*) tracing with optional JSONL export and metrics summary."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from infergate.models import RequestMetric


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return round(ordered[idx], 2)


class JsonlSpanExporter(SpanExporter):
    """Lightweight OpenTelemetry exporter appending GenAI spans as JSONL (no collector needed)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines: list[str] = []
        for span in spans:
            ctx = span.get_span_context()
            record: dict[str, Any] = {
                "name": span.name,
                "trace_id": format(ctx.trace_id, "032x") if ctx else "",
                "span_id": format(ctx.span_id, "016x") if ctx else "",
                "start_ns": span.start_time,
                "end_ns": span.end_time,
                "attributes": dict(span.attributes or {}),
            }
            lines.append(json.dumps(record, ensure_ascii=False))
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            for line in lines:
                handle.write(line + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class TelemetryRecorder:
    """Tracks per-request metrics and emits OpenTelemetry GenAI spans."""

    def __init__(self, *, trace_path: Path | str | None = None) -> None:
        self._metrics: list[RequestMetric] = []
        self._tracer_provider = TracerProvider()
        if trace_path is not None:
            exporter = JsonlSpanExporter(Path(trace_path))
            self._tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
        self.tracer = self._tracer_provider.get_tracer("infergate", "0.1.0")

    def record(self, metric: RequestMetric) -> None:
        """Record a metric and emit a compact OpenTelemetry gen_ai.* span."""
        self._metrics.append(metric)
        with self.tracer.start_as_current_span("gen_ai.chat.completion") as span:
            span.set_attribute("gen_ai.system", metric.provider or "infergate")
            span.set_attribute("gen_ai.request.model", metric.model or "none")
            span.set_attribute("gen_ai.usage.input_tokens", metric.prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", metric.completion_tokens)
            span.set_attribute("infergate.status", metric.status)
            span.set_attribute("infergate.tier", metric.tier or "none")
            span.set_attribute("infergate.cache", "HIT" if metric.cache_hit else "MISS")
            span.set_attribute("infergate.escalated", metric.escalated)
            span.set_attribute("infergate.fallback", metric.fallback_used)
            span.set_attribute("infergate.json_repaired", metric.json_repaired)
            span.set_attribute("infergate.pii_redactions", metric.pii_redactions)
            span.set_attribute("infergate.cost_usd", round(metric.cost_usd, 8))
            span.set_attribute("infergate.latency_ms", round(metric.latency_ms, 2))

    def summary(self) -> dict[str, Any]:
        """Compute aggregate gateway metrics for GET /metrics."""
        total = len(self._metrics)
        completed = [m for m in self._metrics if m.status == "completed"]
        blocked = sum(1 for m in self._metrics if m.status == "blocked")
        errors = sum(1 for m in self._metrics if m.status == "error")
        cache_hits = sum(1 for m in completed if m.cache_hit)
        escalations = sum(1 for m in self._metrics if m.escalated)
        fallbacks = sum(1 for m in self._metrics if m.fallback_used)
        pii_redactions = sum(m.pii_redactions for m in self._metrics)
        tier_counts = {
            "fast": sum(1 for m in completed if m.tier == "fast" and not m.cache_hit),
            "frontier": sum(1 for m in completed if m.tier == "frontier" and not m.cache_hit),
        }
        total_cost = sum(m.cost_usd for m in self._metrics)
        baseline_cost = sum(m.baseline_cost_usd for m in self._metrics)
        saved_pct = (
            ((baseline_cost - total_cost) / baseline_cost) * 100.0 if baseline_cost > 0.0 else 0.0
        )
        latencies = [m.latency_ms for m in completed]
        return {
            "total_requests": total,
            "completed_requests": len(completed),
            "blocked_requests": blocked,
            "error_requests": errors,
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / len(completed), 4) if completed else 0.0,
            "tier_counts": tier_counts,
            "escalations": escalations,
            "fallbacks": fallbacks,
            "pii_redactions": pii_redactions,
            "total_cost_usd": round(total_cost, 6),
            "baseline_frontier_cost_usd": round(baseline_cost, 6),
            "cost_saved_pct": round(saved_pct, 2),
            "p50_ms": _percentile(latencies, 0.50),
            "p95_ms": _percentile(latencies, 0.95),
            "p99_ms": _percentile(latencies, 0.99),
        }

    def shutdown(self) -> None:
        self._tracer_provider.shutdown()
