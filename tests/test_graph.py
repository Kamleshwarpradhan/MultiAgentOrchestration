from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Command

from orchestrator.agents.specialists import SpecialistOutput
from orchestrator.graph import build_graph
from orchestrator.state import (
    ExecutionPlan,
    ReviewResult,
    SpecialistType,
    Subtask,
)
from orchestrator.tools import build_default_registry


class ScriptedStructuredRunnable:
    def __init__(self, handler) -> None:
        self._handler = handler

    def invoke(self, messages: list) -> Any:
        return self._handler(messages)


class ScriptedSupervisorLLM:
    def __init__(self, plan: ExecutionPlan, final_text: str = "Synthesized final report.") -> None:
        self._plan = plan
        self._final_text = final_text
        self.synthesis_prompts: list[str] = []

    def with_structured_output(self, schema: type[ExecutionPlan]) -> ScriptedStructuredRunnable:
        return ScriptedStructuredRunnable(lambda _msgs: self._plan)

    def invoke(self, messages: list) -> AIMessage:
        self.synthesis_prompts.append(str(messages[-1].content))
        return AIMessage(content=self._final_text)


class ScriptedSpecialistLLM:
    """Routes scripted tool calls / outputs per subtask ID found in the prompt."""

    def __init__(self, handlers: dict[str, Any]) -> None:
        self._handlers = handlers
        self.seen_prompts: dict[str, list[str]] = {}
        self.attempt_counts: dict[str, int] = {}

    def _extract_subtask_id(self, messages: list) -> str:
        text = "\n".join(str(m.content) for m in messages)
        for sid in self._handlers:
            if f"Your subtask ({sid}):" in text:
                return sid
        raise AssertionError(f"Could not find subtask id in messages: {text}")

    def bind_tools(self, tools: list) -> "ScriptedSpecialistLLM":
        return self

    def invoke(self, messages: list) -> AIMessage:
        sid = self._extract_subtask_id(messages)
        self.seen_prompts.setdefault(sid, []).append(str(messages[1].content))
        has_tool_message = any(m.type == "tool" for m in messages)
        if not has_tool_message:
            self.attempt_counts[sid] = self.attempt_counts.get(sid, 0) + 1
        attempt = self.attempt_counts[sid]
        return self._handlers[sid]["turn"](attempt, messages)

    def with_structured_output(self, schema: type[SpecialistOutput]) -> ScriptedStructuredRunnable:
        def _produce(messages: list) -> SpecialistOutput:
            sid = self._extract_subtask_id(messages)
            attempt = self.attempt_counts[sid]
            return self._handlers[sid]["final"](attempt, messages)

        return ScriptedStructuredRunnable(_produce)


class ScriptedReviewerLLM:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.reviewed_subtasks: list[str] = []

    def with_structured_output(self, schema: type[ReviewResult]) -> ScriptedStructuredRunnable:
        def _produce(messages: list) -> ReviewResult:
            text = str(messages[-1].content)
            # Parse "Subtask ID: <id>" from reviewer prompt
            sid = ""
            for line in text.splitlines():
                if line.startswith("Subtask ID: "):
                    sid = line.removeprefix("Subtask ID: ").strip()
                    break
            self.reviewed_subtasks.append(sid)
            return self._handler(sid, text)

        return ScriptedStructuredRunnable(_produce)


def test_graph_parallel_then_sequential_wave(tmp_path: Path) -> None:
    registry = build_default_registry(
        sandbox_dir=tmp_path,
        search_fn=lambda q, n: [{"title": "LangGraph", "url": "https://example.com", "snippet": "State graph"}],
    )
    plan = ExecutionPlan(
        goal_summary="Gather research and DB metrics in parallel, then write summary",
        subtasks=[
            Subtask(
                id="t1",
                description="Research LangGraph state machines",
                assigned_specialist=SpecialistType.RESEARCH,
                dependencies=[],
                required_input=["topic"],
                expected_output_format=["notes"],
                estimated_complexity="low",
            ),
            Subtask(
                id="t2",
                description="Query latency metrics from DB",
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=["metrics table"],
                expected_output_format=["stats"],
                estimated_complexity="low",
            ),
            Subtask(
                id="t3",
                description="Combine research and metrics into report",
                assigned_specialist=SpecialistType.WRITING,
                dependencies=["t1", "t2"],
                required_input=["t1 notes", "t2 stats"],
                expected_output_format=["markdown"],
                estimated_complexity="medium",
            ),
        ],
    )

    supervisor_llm = ScriptedSupervisorLLM(plan, final_text="Complete Phase 1 report delivered.")
    specialist_llm = ScriptedSpecialistLLM(
        {
            "t1": {
                "turn": lambda _a, msgs: (
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "c1", "name": "web_search", "args": {"query": "LangGraph"}}],
                    )
                    if not any(m.type == "tool" for m in msgs)
                    else AIMessage(content="Got search results.")
                ),
                "final": lambda _a, _m: SpecialistOutput(
                    summary="LangGraph is a stateful workflow engine.", details="StateGraph + Send", confidence=0.92
                ),
            },
            "t2": {
                "turn": lambda _a, msgs: (
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "c2", "name": "database_query", "args": {"query": "SELECT category, value FROM metrics"}}
                        ],
                    )
                    if not any(m.type == "tool" for m in msgs)
                    else AIMessage(content="Got DB rows.")
                ),
                "final": lambda _a, _m: SpecialistOutput(
                    summary="Metrics retrieved (4 rows).", details="Latency dropped 120.5 -> 98.2", confidence=0.95
                ),
            },
            "t3": {
                "turn": lambda _a, _m: AIMessage(content="Drafted from t1 and t2."),
                "final": lambda _a, _m: SpecialistOutput(
                    summary="Report drafted.", details="Combined research and DB findings.", confidence=0.90
                ),
            },
        }
    )
    reviewer_llm = ScriptedReviewerLLM(
        lambda sid, _text: ReviewResult(
            subtask_id=sid, approved=True, confidence=0.91, feedback="Looks good", issues=[]
        )
    )

    app = build_graph(
        registry=registry,
        supervisor_llm=supervisor_llm,  # type: ignore[arg-type]
        specialist_llm=specialist_llm,  # type: ignore[arg-type]
        reviewer_llm=reviewer_llm,  # type: ignore[arg-type]
    )

    result = app.invoke(
        {"user_request": "Research LangGraph and analyze metrics"},
        config={"configurable": {"thread_id": "test-waves"}},
    )

    assert result["final_output"] == "Complete Phase 1 report delivered."
    assert set(result["completed_subtasks"].keys()) == {"t1", "t2", "t3"}
    assert all(r.approved for r in result["review_results"].values())

    # Wave 2 (t3) received both t1 and t2 outputs in its prompt
    t3_prompt = specialist_llm.seen_prompts["t3"][0]
    assert "LangGraph is a stateful workflow engine." in t3_prompt
    assert "Metrics retrieved (4 rows)." in t3_prompt

    # Both tools logged in ToolRegistry
    assert len(registry.get_logs(tool_name="web_search")) == 1
    assert len(registry.get_logs(tool_name="database_query")) == 1


def test_graph_retries_on_failure_and_reviewer_rejection(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    plan = ExecutionPlan(
        goal_summary="Test failure retry and reviewer feedback retry",
        subtasks=[
            Subtask(
                id="t1",
                description="Draft summary",
                assigned_specialist=SpecialistType.WRITING,
                dependencies=[],
                required_input=[],
                expected_output_format=["text"],
                estimated_complexity="low",
            )
        ],
    )

    def t1_turn(attempt: int, _msgs: list) -> AIMessage:
        if attempt == 1:
            raise RuntimeError("Transient formatting crash")
        return AIMessage(content="Recovered on attempt 2.")

    specialist_llm = ScriptedSpecialistLLM(
        {
            "t1": {
                "turn": t1_turn,
                "final": lambda _a, _m: SpecialistOutput(
                    summary="Recovered summary", details="Clean output", confidence=0.88
                ),
            }
        }
    )
    reviewer_llm = ScriptedReviewerLLM(
        lambda sid, _t: ReviewResult(
            subtask_id=sid, approved=True, confidence=0.90, feedback="Approved", issues=[]
        )
    )
    supervisor_llm = ScriptedSupervisorLLM(plan, final_text="Done after retry.")

    app = build_graph(
        registry=registry,
        supervisor_llm=supervisor_llm,  # type: ignore[arg-type]
        specialist_llm=specialist_llm,  # type: ignore[arg-type]
        reviewer_llm=reviewer_llm,  # type: ignore[arg-type]
    )

    result = app.invoke(
        {"user_request": "Write summary"},
        config={"configurable": {"thread_id": "test-retry-fail"}},
    )

    assert result["final_output"] == "Done after retry."
    assert result["retry_count"]["t1"] == 2
    assert result["completed_subtasks"]["t1"].status == "Success"
    assert "Transient formatting crash" in specialist_llm.seen_prompts["t1"][1]


def test_graph_retries_on_reviewer_rejection_with_feedback(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    plan = ExecutionPlan(
        goal_summary="Test reviewer rejection feedback loop",
        subtasks=[
            Subtask(
                id="t1",
                description="Summarize metrics",
                assigned_specialist=SpecialistType.WRITING,
                dependencies=[],
                required_input=[],
                expected_output_format=["bullet list"],
                estimated_complexity="low",
            )
        ],
    )

    specialist_llm = ScriptedSpecialistLLM(
        {
            "t1": {
                "turn": lambda _a, _m: AIMessage(content="Done"),
                "final": lambda attempt, _m: SpecialistOutput(
                    summary=f"Attempt {attempt}",
                    details="v1 vague" if attempt == 1 else "v2 with exact latency numbers",
                    confidence=0.85,
                ),
            }
        }
    )

    review_calls = {"n": 0}

    def review_handler(sid: str, _text: str) -> ReviewResult:
        review_calls["n"] += 1
        if review_calls["n"] == 1:
            return ReviewResult(
                subtask_id=sid,
                approved=False,
                confidence=0.45,
                feedback="Include exact latency numbers",
                issues=["Missing numbers"],
            )
        return ReviewResult(
            subtask_id=sid, approved=True, confidence=0.92, feedback="All good", issues=[]
        )

    app = build_graph(
        registry=registry,
        supervisor_llm=ScriptedSupervisorLLM(plan, final_text="Approved after revision."),  # type: ignore[arg-type]
        specialist_llm=specialist_llm,  # type: ignore[arg-type]
        reviewer_llm=ScriptedReviewerLLM(review_handler),  # type: ignore[arg-type]
    )

    result = app.invoke(
        {"user_request": "Summarize metrics"},
        config={"configurable": {"thread_id": "test-retry-review"}},
    )

    assert result["final_output"] == "Approved after revision."
    assert result["retry_count"]["t1"] == 2
    assert "Include exact latency numbers" in specialist_llm.seen_prompts["t1"][1]


def test_graph_human_escalation_interrupt_and_resume(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    plan = ExecutionPlan(
        goal_summary="Trigger low-confidence human escalation and resume",
        subtasks=[
            Subtask(
                id="t1",
                description="Estimate uncertain forecast",
                assigned_specialist=SpecialistType.RESEARCH,
                dependencies=[],
                required_input=[],
                expected_output_format=["text"],
                estimated_complexity="high",
            )
        ],
    )

    supervisor_llm = ScriptedSupervisorLLM(plan, final_text="Final answer incorporating human approval.")
    specialist_llm = ScriptedSpecialistLLM(
        {
            "t1": {
                "turn": lambda _a, _m: AIMessage(content="Low certainty estimate."),
                "final": lambda _a, _m: SpecialistOutput(
                    summary="Uncertain projection", details="Needs human sign-off", confidence=0.35
                ),
            }
        }
    )
    reviewer_llm = ScriptedReviewerLLM(
        lambda sid, _t: ReviewResult(
            subtask_id=sid,
            approved=True,
            confidence=0.40,  # Below settings.confidence_threshold (0.6)
            feedback="Format OK, but confidence is low",
            issues=[],
        )
    )

    app = build_graph(
        registry=registry,
        supervisor_llm=supervisor_llm,  # type: ignore[arg-type]
        specialist_llm=specialist_llm,  # type: ignore[arg-type]
        reviewer_llm=reviewer_llm,  # type: ignore[arg-type]
    )
    thread_cfg = {"configurable": {"thread_id": "test-hitl"}}

    # 1. Initial run should pause at human_escalation with rich operator context
    paused = app.invoke({"user_request": "Forecast Q1 growth"}, config=thread_cfg)
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert "t1" in payload["reason"]
    assert payload["recommended_action"] == "approve"
    assert payload["subtasks"][0]["output"]["summary"] == "Uncertain projection"
    assert set(payload["options"].keys()) == {"approve", "retry", "reject", "modify", "take_over"}

    # 2. Resume with human operator decision
    resumed = app.invoke(
        Command(resume="Approved by operator with disclaimer."),
        config=thread_cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["human_decision"] == "Approved by operator with disclaimer."
    assert resumed["needs_human_escalation"] is False
    assert resumed["final_output"] == "Final answer incorporating human approval."
    assert "Approved by operator with disclaimer." in supervisor_llm.synthesis_prompts[0]


def test_graph_human_escalation_retry_branch(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    plan = ExecutionPlan(
        goal_summary="Test human retry branch",
        subtasks=[
            Subtask(
                id="t1",
                description="Fetch baseline",
                assigned_specialist=SpecialistType.RESEARCH,
                dependencies=[],
                required_input=[],
                expected_output_format=["text"],
                estimated_complexity="medium",
            ),
            Subtask(
                id="t2",
                description="Write final memo",
                assigned_specialist=SpecialistType.WRITING,
                dependencies=["t1"],
                required_input=["t1 baseline"],
                expected_output_format=["text"],
                estimated_complexity="low",
            ),
        ],
    )

    specialist_llm = ScriptedSpecialistLLM(
        {
            "t1": {
                "turn": lambda _a, _m: AIMessage(content="Fetched."),
                "final": lambda attempt, _m: SpecialistOutput(
                    summary=f"t1 attempt {attempt}",
                    details="Weak estimate" if attempt == 1 else "Verified baseline 98.2ms",
                    confidence=0.35 if attempt == 1 else 0.94,
                ),
            },
            "t2": {
                "turn": lambda _a, _m: AIMessage(content="Memo written."),
                "final": lambda _a, _m: SpecialistOutput(
                    summary="Final memo", details="Uses verified baseline", confidence=0.92
                ),
            },
        }
    )

    t1_reviews = {"n": 0}

    def review_handler(sid: str, _t: str) -> ReviewResult:
        if sid == "t1":
            t1_reviews["n"] += 1
            if t1_reviews["n"] == 1:
                return ReviewResult(
                    subtask_id="t1",
                    approved=True,
                    confidence=0.40,
                    feedback="Low confidence",
                    issues=[],
                )
        return ReviewResult(subtask_id=sid, approved=True, confidence=0.93, feedback="OK", issues=[])

    app = build_graph(
        registry=registry,
        supervisor_llm=ScriptedSupervisorLLM(plan, final_text="Completed after human retry."),  # type: ignore[arg-type]
        specialist_llm=specialist_llm,  # type: ignore[arg-type]
        reviewer_llm=ScriptedReviewerLLM(review_handler),  # type: ignore[arg-type]
    )
    thread_cfg = {"configurable": {"thread_id": "test-hitl-retry"}}

    paused = app.invoke({"user_request": "Produce verified memo"}, config=thread_cfg)
    assert "__interrupt__" in paused

    resumed = app.invoke(
        Command(resume="retry: Verify baseline from official SQLite metrics"),
        config=thread_cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["final_output"] == "Completed after human retry."
    assert "Verify baseline from official SQLite metrics" in specialist_llm.seen_prompts["t1"][1]
    assert "t2" in resumed["completed_subtasks"]


def test_graph_human_escalation_reject_branch(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    plan = ExecutionPlan(
        goal_summary="Test human reject branch",
        subtasks=[
            Subtask(
                id="t1",
                description="Risky action",
                assigned_specialist=SpecialistType.RESEARCH,
                dependencies=[],
                required_input=[],
                expected_output_format=["text"],
                estimated_complexity="high",
            )
        ],
    )

    supervisor_llm = ScriptedSupervisorLLM(plan, final_text="Should never be reached")
    specialist_llm = ScriptedSpecialistLLM(
        {
            "t1": {
                "turn": lambda _a, _m: AIMessage(content="Attempted."),
                "final": lambda _a, _m: SpecialistOutput(
                    summary="Unverified", details="No source", confidence=0.20
                ),
            }
        }
    )
    reviewer_llm = ScriptedReviewerLLM(
        lambda sid, _t: ReviewResult(
            subtask_id=sid,
            approved=False,
            confidence=0.20,
            feedback="No evidence",
            issues=["Missing source"],
        )
    )

    app = build_graph(
        registry=registry,
        supervisor_llm=supervisor_llm,  # type: ignore[arg-type]
        specialist_llm=specialist_llm,  # type: ignore[arg-type]
        reviewer_llm=reviewer_llm,  # type: ignore[arg-type]
    )
    thread_cfg = {"configurable": {"thread_id": "test-hitl-reject"}}

    # First run retries once automatically (max_retries=2), then escalates on attempt 2
    paused = app.invoke({"user_request": "Run risky task"}, config=thread_cfg)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["recommended_action"] == "retry"

    resumed = app.invoke(
        Command(resume="reject: Insufficient evidence to proceed"),
        config=thread_cfg,
    )
    assert "__interrupt__" not in resumed
    assert resumed["human_decision"] == "REJECTED: Insufficient evidence to proceed"
    assert "Task stopped by human operator: Insufficient evidence to proceed" == resumed["final_output"]
    assert supervisor_llm.synthesis_prompts == []  # Synthesis was skipped!
