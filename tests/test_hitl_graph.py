from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Command

from orchestrator.agents.specialists import SpecialistOutput
from orchestrator.graph import build_graph
from orchestrator.hitl import ApprovalLevel, ApprovalQueueStore, HumanAction
from orchestrator.state import ExecutionPlan, ReviewResult, SpecialistType, Subtask
from orchestrator.tools import build_default_registry


class _StructuredStub:
    def __init__(self, fn) -> None:
        self._fn = fn

    def invoke(self, messages: list) -> Any:
        return self._fn(messages)


class _PlanSequenceSupervisorLLM:
    def __init__(self, plans: list[ExecutionPlan], final_text: str = "Synthesized OK.") -> None:
        self._plans = list(plans)
        self._final_text = final_text
        self.planning_prompts: list[str] = []

    def with_structured_output(self, _schema: type) -> _StructuredStub:
        def _plan(messages: list) -> ExecutionPlan:
            self.planning_prompts.append(str(messages[-1].content))
            return self._plans.pop(0)

        return _StructuredStub(_plan)

    def invoke(self, _messages: list) -> AIMessage:
        return AIMessage(content=self._final_text)


class _SimpleSpecialistLLM:
    def __init__(self, confidence: float = 0.9, fail_always: bool = False) -> None:
        self._confidence = confidence
        self._fail_always = fail_always

    def bind_tools(self, _tools: list) -> "_SimpleSpecialistLLM":
        return self

    def invoke(self, _messages: list) -> AIMessage:
        if self._fail_always:
            raise RuntimeError("External endpoint down")
        return AIMessage(content="Done.")

    def with_structured_output(self, _schema: type) -> _StructuredStub:
        return _StructuredStub(
            lambda _m: SpecialistOutput(summary="Subtask output", details="Full details", confidence=self._confidence)
        )


class _FixedReviewerLLM:
    def __init__(self, confidence: float = 0.92, approved: bool = True) -> None:
        self._confidence = confidence
        self._approved = approved

    def with_structured_output(self, _schema: type) -> _StructuredStub:
        return _StructuredStub(
            lambda _m: ReviewResult(
                subtask_id="t1",
                approved=self._approved,
                confidence=self._confidence,
                feedback="Reviewed",
                issues=[],
            )
        )


def _plan(confidence: float = 0.9, desc: str = "Query metrics") -> ExecutionPlan:
    return ExecutionPlan(
        goal_summary=desc,
        plan_confidence=confidence,
        reasoning="Planned subtasks",
        subtasks=[
            Subtask(
                id="t1",
                description=desc,
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=[],
                expected_output_format=["text"],
                estimated_complexity="low",
            )
        ],
    )


def test_pre_plan_modify_then_approve_with_queue(tmp_path: Path) -> None:
    queue = ApprovalQueueStore()
    sup_llm = _PlanSequenceSupervisorLLM(
        [
            _plan(confidence=0.45, desc="Initial uncertain plan"),
            _plan(confidence=0.90, desc="Revised safe plan"),
        ],
        final_text="Executed revised plan.",
    )
    app = build_graph(
        registry=build_default_registry(sandbox_dir=tmp_path),
        supervisor_llm=sup_llm,  # type: ignore[arg-type]
        specialist_llm=_SimpleSpecialistLLM(confidence=0.92),  # type: ignore[arg-type]
        reviewer_llm=_FixedReviewerLLM(confidence=0.92),  # type: ignore[arg-type]
        approval_queue=queue,
    )
    cfg = {"configurable": {"thread_id": "hitl-plan-modify"}}

    # 1. Low plan_confidence pauses BEFORE specialist runs
    paused = app.invoke({"user_request": "Analyze metrics", "user_id": "alice"}, config=cfg)
    assert "__interrupt__" in paused
    pending = queue.list_items(status="pending", user_id="alice")
    assert len(pending) == 1
    assert pending[0].level == ApprovalLevel.APPROVE_PLAN
    assert pending[0].stage == "planning"

    # 2. Human selects MODIFY -> re-runs planning with feedback -> second plan has 0.90 confidence -> proceeds!
    resumed = app.invoke(
        Command(resume={"action": "modify", "note": "Keep it read-only on metrics"}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["final_output"] == "Executed revised plan."
    assert "Keep it read-only on metrics" in sup_llm.planning_prompts[1]
    resolved = queue.get(pending[0].review_id)
    assert resolved is not None and resolved.human_action == HumanAction.MODIFY


def test_pre_plan_take_over_skips_agents(tmp_path: Path) -> None:
    queue = ApprovalQueueStore()
    app = build_graph(
        registry=build_default_registry(sandbox_dir=tmp_path),
        supervisor_llm=_PlanSequenceSupervisorLLM([_plan(confidence=0.9, desc="Delete old records")]),  # type: ignore[arg-type]
        specialist_llm=_SimpleSpecialistLLM(),  # type: ignore[arg-type]
        reviewer_llm=_FixedReviewerLLM(),  # type: ignore[arg-type]
        approval_queue=queue,
    )
    cfg = {"configurable": {"thread_id": "hitl-plan-takeover"}}

    paused = app.invoke({"user_request": "Delete old records", "user_id": "alice"}, config=cfg)
    assert "__interrupt__" in paused

    resumed = app.invoke(
        Command(resume={"action": "take_over", "note": "Human handled deletion safely offline."}),
        config=cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["final_output"] == "Human handled deletion safely offline."
    assert resumed["completed_subtasks"] == {}  # No specialist ran!


def test_non_blocking_notify_does_not_pause(tmp_path: Path) -> None:
    queue = ApprovalQueueStore()
    app = build_graph(
        registry=build_default_registry(sandbox_dir=tmp_path),
        supervisor_llm=_PlanSequenceSupervisorLLM([_plan(confidence=0.95)], final_text="Completed with notify."),  # type: ignore[arg-type]
        specialist_llm=_SimpleSpecialistLLM(confidence=0.65),  # type: ignore[arg-type]
        reviewer_llm=_FixedReviewerLLM(confidence=0.65),  # type: ignore[arg-type]
        approval_queue=queue,
    )

    result = app.invoke(
        {"user_request": "Summarize metrics", "user_id": "alice"},
        config={"configurable": {"thread_id": "hitl-notify"}},
    )
    assert "__interrupt__" not in result
    assert result["final_output"] == "Completed with notify."

    notifications = queue.list_items(status="notified", user_id="alice")
    assert len(notifications) == 1
    assert notifications[0].level == ApprovalLevel.NOTIFY


def test_two_failures_trigger_take_over_level(tmp_path: Path) -> None:
    queue = ApprovalQueueStore()
    app = build_graph(
        registry=build_default_registry(sandbox_dir=tmp_path),
        supervisor_llm=_PlanSequenceSupervisorLLM([_plan(confidence=0.95)]),  # type: ignore[arg-type]
        specialist_llm=_SimpleSpecialistLLM(fail_always=True),  # type: ignore[arg-type]
        reviewer_llm=_FixedReviewerLLM(),  # type: ignore[arg-type]
        approval_queue=queue,
    )
    cfg = {"configurable": {"thread_id": "hitl-takeover-2x"}}

    paused = app.invoke({"user_request": "Fetch external stats", "user_id": "alice"}, config=cfg)
    assert "__interrupt__" in paused
    pending = queue.list_items(status="pending", user_id="alice")
    assert len(pending) == 1
    assert pending[0].level == ApprovalLevel.TAKE_OVER

    resumed = app.invoke(
        Command(resume={"action": "take_over", "note": "Manual fallback report delivered."}),
        config=cfg,
    )
    assert resumed["final_output"] == "Manual fallback report delivered."
    resolved = queue.get(pending[0].review_id)
    assert resolved is not None and resolved.human_action == HumanAction.TAKE_OVER
