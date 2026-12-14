from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from orchestrator.agents.specialists import (
    SpecialistOutput,
    _build_specialist_messages,
    make_specialist_node,
    run_specialist_subtask,
)
from orchestrator.state import (
    OrchestratorState,
    ReviewResult,
    SpecialistType,
    Subtask,
    SubtaskResult,
)
from orchestrator.tools import build_default_registry


class FakeStructuredSpecialistRunnable:
    def __init__(self, output: SpecialistOutput) -> None:
        self._output = output

    def invoke(self, messages: list) -> SpecialistOutput:
        self.last_messages = messages
        return self._output


class FakeBoundSpecialistLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.invocations: list[list] = []

    def invoke(self, messages: list) -> AIMessage:
        self.invocations.append(list(messages))
        return self._responses.pop(0)


class FakeSpecialistLLM:
    def __init__(self, responses: list[AIMessage], final_output: SpecialistOutput) -> None:
        self._bound = FakeBoundSpecialistLLM(responses)
        self._final_output = final_output
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools: list) -> FakeBoundSpecialistLLM:
        self.bound_tool_names = [t.name for t in tools]
        return self._bound

    def invoke(self, messages: list) -> AIMessage:
        return self._bound.invoke(messages)

    def with_structured_output(self, schema: type[SpecialistOutput]) -> FakeStructuredSpecialistRunnable:
        assert schema is SpecialistOutput
        return FakeStructuredSpecialistRunnable(self._final_output)


def _make_state(**overrides) -> OrchestratorState:
    base: OrchestratorState = {
        "task_id": "abc12345",
        "user_request": "Write a note after checking metrics",
        "plan": None,
        "completed_subtasks": {},
        "review_results": {},
        "retry_count": {},
        "needs_human_escalation": False,
        "escalation_reason": None,
        "human_decision": None,
        "final_output": None,
        "execution_trace": [],
    }
    base.update(overrides)
    return base


def test_specialist_executes_tool_loop_and_logs(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    subtask = Subtask(
        id="t1",
        description="Query latency metrics",
        assigned_specialist=SpecialistType.DATA_ANALYSIS,
        dependencies=[],
        required_input=["metrics table"],
        expected_output_format=["JSON summary"],
        estimated_complexity="low",
    )

    fake_llm = FakeSpecialistLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "database_query",
                        "args": {"query": "SELECT category, value FROM metrics LIMIT 2"},
                    }
                ],
            ),
            AIMessage(content="I have the metrics."),
        ],
        final_output=SpecialistOutput(
            summary="Retrieved 2 metric rows.",
            details="latency_ms values: 120.5, 98.2",
            confidence=0.93,
        ),
    )

    result = run_specialist_subtask(
        subtask, _make_state(), registry, llm=fake_llm  # type: ignore[arg-type]
    )

    assert set(fake_llm.bound_tool_names) == {"database_query", "code_execution", "api_call", "file_read"}
    assert result.status == "Success"
    assert result.confidence == 0.93
    assert result.attempts == 1
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["tool"] == "database_query"
    assert result.tool_calls[0]["output"]["row_count"] == 2
    assert len(registry.get_logs(tool_name="database_query")) == 1
    assert isinstance(fake_llm._bound.invocations[1][-1], ToolMessage)


def test_specialist_handles_disallowed_tool_and_max_steps_exceeded(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    subtask = Subtask(
        id="t2",
        description="Draft report",
        assigned_specialist=SpecialistType.WRITING,
        dependencies=[],
        required_input=[],
        expected_output_format=["Markdown"],
        estimated_complexity="low",
    )

    # LLM keeps calling an unauthorized tool past max_steps=2
    fake_llm = FakeSpecialistLLM(
        responses=[
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "database_query", "args": {"query": "SELECT 1"}}]),
            AIMessage(content="", tool_calls=[{"id": "c2", "name": "database_query", "args": {"query": "SELECT 1"}}]),
        ],
        final_output=SpecialistOutput(summary="unused", details="unused", confidence=0.5),
    )

    result = run_specialist_subtask(
        subtask, _make_state(retry_count={"t2": 1}), registry, llm=fake_llm, max_steps=2  # type: ignore[arg-type]
    )

    assert result.status == "Failed"
    assert result.confidence == 0.0
    assert result.attempts == 2
    assert "exceeded max_steps" in (result.error or "")
    assert "not available to writing" in result.tool_calls[0]["output"]


def test_build_specialist_messages_includes_dependencies_and_feedback() -> None:
    subtask = Subtask(
        id="t2",
        description="Summarize findings",
        assigned_specialist=SpecialistType.WRITING,
        dependencies=["t1"],
        required_input=["t1 output"],
        expected_output_format=["bullets"],
        estimated_complexity="low",
    )
    state = _make_state(
        completed_subtasks={
            "t1": SubtaskResult(subtask_id="t1", status="Success", output={"summary": "Avg latency 109ms"}, confidence=0.9)
        },
        review_results={
            "t2": ReviewResult(
                subtask_id="t2",
                approved=False,
                confidence=0.4,
                feedback="Add concrete numbers",
                issues=["Missing latency numbers"],
            )
        },
    )

    msgs = _build_specialist_messages(subtask, state)
    human_text = str(msgs[1].content)
    assert "Avg latency 109ms" in human_text
    assert "Reviewer REJECTED previous output" in human_text
    assert "Missing latency numbers" in human_text


def test_make_specialist_node_returns_partial_state_update(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    subtask = Subtask(
        id="t1",
        description="Write hello.txt",
        assigned_specialist=SpecialistType.WRITING,
        dependencies=[],
        required_input=[],
        expected_output_format=["file"],
        estimated_complexity="low",
    )
    fake_llm = FakeSpecialistLLM(
        responses=[AIMessage(content="Done without tools.")],
        final_output=SpecialistOutput(summary="Wrote text", details="Hello", confidence=0.88),
    )
    node = make_specialist_node(registry, llm=fake_llm)  # type: ignore[arg-type]

    update = node({**_make_state(), "subtask": subtask})
    assert update["completed_subtasks"]["t1"].status == "Success"
    assert update["retry_count"] == {"t1": 1}
    assert update["execution_trace"][0]["node"] == "specialist:writing"
