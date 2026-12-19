from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SpanStatus(str, Enum):
    """UI status bucket used for color-coding nodes in the Trace Explorer."""

    SUCCESS = "success"
    WARNING = "warning"
    FAILURE = "failure"
    ESCALATED = "escalated"


class SpanRecord(BaseModel):
    """Normalized OpenTelemetry span stored in SQLite for trace exploration & analytics."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    task_id: str
    user_id: str = "default_user"
    name: str
    agent: str = "system"  # e.g. supervisor, specialist:research, reviewer, tool, memory, hitl
    status: SpanStatus = SpanStatus.SUCCESS
    start_time_ns: int
    end_time_ns: int
    duration_ms: float
    attributes: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None


class TraceTreeNode(BaseModel):
    """Recursive tree representation of a SpanRecord and its child spans."""

    span: SpanRecord
    children: list["TraceTreeNode"] = Field(default_factory=list)


class TraceSummary(BaseModel):
    """Lightweight summary row returned by GET /traces."""

    task_id: str
    trace_id: str
    user_id: str
    root_name: str
    status: SpanStatus
    duration_ms: float
    span_count: int
    started_at_ns: int


class TaskTrace(BaseModel):
    """Full hierarchical trace for a single task execution."""

    task_id: str
    trace_id: str
    user_id: str
    status: SpanStatus
    total_duration_ms: float
    roots: list[TraceTreeNode] = Field(default_factory=list)
    flat_spans: list[SpanRecord] = Field(default_factory=list)
