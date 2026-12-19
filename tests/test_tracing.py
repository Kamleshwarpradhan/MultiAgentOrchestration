from __future__ import annotations

import pytest

from orchestrator.observability.schemas import SpanStatus
from orchestrator.observability.tracing import TraceStore, build_tracer, trace_span


def test_trace_span_noop_when_tracer_is_none() -> None:
    with trace_span(None, "planning", task_id="t-noop", agent="supervisor") as span:
        assert span is None


def test_trace_store_builds_nested_tree_and_summary() -> None:
    store = TraceStore(":memory:")
    tracer = build_tracer(store)

    with trace_span(tracer, "task.run", task_id="task-1", agent="system", user_id="alice"):
        with trace_span(
            tracer,
            "planning",
            task_id="task-1",
            agent="supervisor",
            user_id="alice",
            attributes={"orchestrator.plan_confidence": 0.92, "orchestrator.memories": ["m1", "m2"]},
        ):
            pass

        with trace_span(
            tracer,
            "specialist.t1",
            task_id="task-1",
            agent="specialist:research",
            user_id="alice",
        ):
            with trace_span(
                tracer,
                "tool.web_search",
                task_id="task-1",
                agent="tool",
                user_id="alice",
                attributes={"orchestrator.tool": "web_search"},
            ):
                pass

    tree = store.get_trace_tree("task-1")
    assert tree is not None
    assert tree.task_id == "task-1"
    assert tree.status == SpanStatus.SUCCESS
    assert len(tree.roots) == 1
    root = tree.roots[0]
    assert root.span.name == "task.run"
    assert [c.span.name for c in root.children] == ["planning", "specialist.t1"]
    assert [c.span.name for c in root.children[1].children] == ["tool.web_search"]

    summaries = store.list_traces(user_id="alice")
    assert len(summaries) == 1
    assert summaries[0].task_id == "task-1"
    assert summaries[0].span_count == 4
    assert summaries[0].root_name == "task.run"
    assert summaries[0].status == SpanStatus.SUCCESS


def test_trace_span_records_failure_and_worst_status_wins() -> None:
    store = TraceStore(":memory:")
    tracer = build_tracer(store)

    with pytest.raises(RuntimeError, match="DB read-only"):
        with trace_span(tracer, "task.run", task_id="task-err", agent="system"):
            with trace_span(tracer, "specialist.t1", task_id="task-err", agent="specialist:data_analysis"):
                raise RuntimeError("DB read-only")

    tree = store.get_trace_tree("task-err")
    assert tree is not None
    assert tree.status == SpanStatus.FAILURE
    assert tree.roots[0].children[0].span.status == SpanStatus.FAILURE
    assert "DB read-only" in (tree.roots[0].children[0].span.error_message or "")

    summaries = store.list_traces()
    assert summaries[0].status == SpanStatus.FAILURE


def test_list_traces_tracks_escalated_status() -> None:
    store = TraceStore(":memory:")
    tracer = build_tracer(store)

    with trace_span(
        tracer,
        "escalation.plan",
        task_id="task-esc",
        agent="hitl",
        attributes={"orchestrator.status": "escalated"},
    ):
        pass

    summaries = store.list_traces()
    assert len(summaries) == 1
    assert summaries[0].status == SpanStatus.ESCALATED
