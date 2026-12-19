from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode, Tracer

from orchestrator.observability.schemas import (
    SpanRecord,
    SpanStatus,
    TaskTrace,
    TraceSummary,
    TraceTreeNode,
)


def _format_id(value: int | None, width: int) -> str | None:
    """Convert an integer OTel trace_id/span_id into fixed-width lowercase hex."""
    if not value:
        return None
    return f"{value:0{width}x}"


def _derive_span_status(otel_span: ReadableSpan, attrs: dict[str, Any]) -> SpanStatus:
    """Determine UI status bucket from explicit orchestrator attribute or OTel status."""
    explicit = attrs.get("orchestrator.status")
    if explicit in {s.value for s in SpanStatus}:
        return SpanStatus(explicit)
    if otel_span.status.status_code == StatusCode.ERROR:
        return SpanStatus.FAILURE
    return SpanStatus.SUCCESS


def readable_span_to_record(otel_span: ReadableSpan) -> SpanRecord:
    """Example helper: convert an OpenTelemetry ReadableSpan into our SpanRecord schema."""
    ctx = otel_span.get_span_context()
    attrs = dict(otel_span.attributes or {})
    start_ns = int(otel_span.start_time or 0)
    end_ns = int(otel_span.end_time or start_ns)
    duration_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 3)

    error_msg: str | None = None
    if otel_span.status.status_code == StatusCode.ERROR:
        error_msg = otel_span.status.description or str(attrs.get("exception.message") or "Span error")

    return SpanRecord(
        trace_id=_format_id(ctx.trace_id, 32) or "",
        span_id=_format_id(ctx.span_id, 16) or "",
        parent_span_id=_format_id(otel_span.parent.span_id, 16) if otel_span.parent else None,
        task_id=str(attrs.get("orchestrator.task_id") or "unknown"),
        user_id=str(attrs.get("orchestrator.user_id") or "default_user"),
        name=otel_span.name,
        agent=str(attrs.get("orchestrator.agent") or "system"),
        status=_derive_span_status(otel_span, attrs),
        start_time_ns=start_ns,
        end_time_ns=end_ns,
        duration_ms=duration_ms,
        attributes=attrs,
        error_message=error_msg,
    )


class TraceStore:
    """SQLite-backed store for OpenTelemetry SpanRecords, summaries, and trace trees."""

    def __init__(self, db_path: str = "./traces.db") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        # Keep a persistent connection when using `:memory:` in unit tests.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    task_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    status TEXT NOT NULL,
                    start_time_ns INTEGER NOT NULL,
                    end_time_ns INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    attributes_json TEXT NOT NULL,
                    error_message TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_spans_task_start ON spans(task_id, start_time_ns)"
            )
            self._conn.commit()

    def save_span(self, record: SpanRecord) -> None:
        """Persist one finished SpanRecord into the `spans` SQLite table.

        TODO (Lesson 4.1 - Step 1):
        - Acquire `self._lock`.
        - Insert or replace into `spans(...)` using parameterized SQL (`?` placeholders).
          Serialize `record.attributes` with `json.dumps(record.attributes, default=str)`.
          Store `record.status.value` for the `status` column.
        - Commit the transaction (`self._conn.commit()`).
        """
        raise NotImplementedError("TODO: implement TraceStore.save_span")

    def list_traces(
        self,
        user_id: str | None = None,
        limit: int = 50,
    ) -> list[TraceSummary]:
        """Return one TraceSummary per task_id, ordered newest first.

        TODO (Lesson 4.1 - Step 2):
        - Query all spans (filtered by `user_id` if provided), ordered by `start_time_ns ASC`.
        - Group rows by `task_id`:
          * `root_name`: name of the first span with `parent_span_id is None` (fallback: first span's name).
          * `status`: overall worst status across the task's spans:
            FAILURE > ESCALATED > WARNING > SUCCESS.
          * `duration_ms`: root span's duration (or `(max_end_ns - min_start_ns) / 1_000_000.0`).
          * `span_count`: number of spans for that `task_id`.
          * `started_at_ns`: earliest `start_time_ns` for that `task_id`.
        - Sort summaries by `started_at_ns` descending and return at most `limit`.
        """
        raise NotImplementedError("TODO: implement TraceStore.list_traces")

    def get_trace_tree(self, task_id: str) -> TaskTrace | None:
        """Reconstruct a hierarchical TaskTrace for `task_id`, or None if no spans exist.

        TODO (Lesson 4.1 - Step 3):
        - Fetch all rows for `task_id` ordered by `start_time_ns ASC`.
          If none exist, return `None`.
        - Convert each SQLite row back into a `SpanRecord` (use `json.loads(row["attributes_json"])`).
        - Build `nodes: dict[str, TraceTreeNode] = {rec.span_id: TraceTreeNode(span=rec) for rec in records}`.
        - Link children to parents:
          If `rec.parent_span_id` exists in `nodes`, append `nodes[rec.span_id]` to
          `nodes[rec.parent_span_id].children`; otherwise append it to `roots`.
        - Compute overall `status` (FAILURE > ESCALATED > WARNING > SUCCESS) and `total_duration_ms`
          (`round((max(r.end_time_ns) - min(r.start_time_ns)) / 1_000_000.0, 3)`).
        - Return `TaskTrace(...)` with `roots` and `flat_spans=records`.
        """
        raise NotImplementedError("TODO: implement TraceStore.get_trace_tree")


class TraceStoreExporter(SpanExporter):
    """Example SpanExporter: forwards every finished OTel span into TraceStore."""

    def __init__(self, store: TraceStore) -> None:
        self._store = store

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for otel_span in spans:
            self._store.save_span(readable_span_to_record(otel_span))
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def build_tracer(store: TraceStore, service_name: str = "multi-agent-orchestrator") -> Tracer:
    """Create an isolated OpenTelemetry Tracer whose spans export directly to `store`."""
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(TraceStoreExporter(store)))
    return provider.get_tracer(service_name)


@contextmanager
def trace_span(
    tracer: Tracer | None,
    name: str,
    *,
    task_id: str,
    agent: str,
    user_id: str = "default_user",
    attributes: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Context manager wrapping `tracer.start_as_current_span` with orchestrator metadata.

    TODO (Lesson 4.1 - Step 4):
    - If `tracer is None`, simply `yield None` and return (keeps tracing optional/no-op).
    - Build base attributes:
      `{"orchestrator.task_id": task_id, "orchestrator.agent": agent, "orchestrator.user_id": user_id}`
      merged with `attributes` (convert any dict/list attribute values to JSON strings or primitives
      since OpenTelemetry only accepts str/bool/int/float/Sequence[primitive]).
    - Open `with tracer.start_as_current_span(name, attributes=clean_attrs) as span:`:
      * Yield `span` inside `try ... except Exception as exc:`.
      * On exception: call `span.record_exception(exc)`, `span.set_status(StatusCode.ERROR, str(exc))`,
        `span.set_attribute("orchestrator.status", SpanStatus.FAILURE.value)`, then re-raise!
    """
    raise NotImplementedError("TODO: implement trace_span")
