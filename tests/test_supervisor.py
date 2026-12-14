from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from orchestrator.agents.supervisor import (
    delivery_node,
    intake_node,
    run_planning,
    run_synthesis,
)
from orchestrator.llm import get_llm
from orchestrator.state import (
    ExecutionPlan,
    OrchestratorState,
    SpecialistType,
    Subtask,
    SubtaskResult,
)


class FakeStructuredRunnable:
    def __init__(self, result: ExecutionPlan) -> None:
        self._result = result

    def invoke(self, messages: list) -> ExecutionPlan:
        self.last_messages = messages
        return self._result


class FakeSupervisorLLM:
    def __init__(self, plan: ExecutionPlan, synthesis_text: str = "Final combined answer.") -> None:
        self._plan = plan
        self._synthesis_text = synthesis_text

    def with_structured_output(self, schema: type[ExecutionPlan]) -> FakeStructuredRunnable:
        assert schema is ExecutionPlan
        return FakeStructuredRunnable(self._plan)

    def invoke(self, messages: list) -> AIMessage:
        self.last_synthesis_messages = messages
        return AIMessage(content=self._synthesis_text)


def test_get_llm_validates_role_and_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from orchestrator import llm as llm_module

    monkeypatch.setattr(llm_module.settings, "gemini_api_key", "")
    with pytest.raises(ValueError, match="gemini_api_key"):
        get_llm("supervisor")

    with pytest.raises(ValueError, match="Unknown agent role"):
        get_llm("invalid_role")  # type: ignore[arg-type]


def test_supervisor_nodes_flow() -> None:
    # 1. Intake
    state: OrchestratorState = {"user_request": "  Analyze Q4 metrics and summarize  "}  # type: ignore[typeddict-item]
    intake_out = intake_node(state)
    state = {**state, **intake_out}

    assert len(state["task_id"]) == 8
    assert state["user_request"] == "Analyze Q4 metrics and summarize"
    assert state["needs_human_escalation"] is False
    assert state["execution_trace"][0]["node"] == "intake"

    # 2. Planning
    expected_plan = ExecutionPlan(
        goal_summary="Analyze metrics then write summary",
        subtasks=[
            Subtask(
                id="t1",
                description="Query metrics table",
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=["metrics table"],
                expected_output_format=["JSON stats"],
                estimated_complexity="low",
            ),
            Subtask(
                id="t2",
                description="Write executive summary",
                assigned_specialist=SpecialistType.WRITING,
                dependencies=["t1"],
                required_input=["stats from t1"],
                expected_output_format=["Markdown"],
                estimated_complexity="low",
            ),
        ],
    )
    fake_llm = FakeSupervisorLLM(expected_plan, synthesis_text="Q4 latency improved by 18%.")
    plan_out = run_planning(state, llm=fake_llm)  # type: ignore[arg-type]
    state = {
        **state,
        "plan": plan_out["plan"],
        "execution_trace": state["execution_trace"] + plan_out["execution_trace"],
    }

    assert state["plan"] == expected_plan
    assert state["execution_trace"][-1]["subtask_ids"] == ["t1", "t2"]

    # 3. Simulate completed subtasks, then Synthesis
    state["completed_subtasks"] = {
        "t1": SubtaskResult(subtask_id="t1", status="Success", output={"avg_latency": 109.3}, confidence=0.92),
        "t2": SubtaskResult(subtask_id="t2", status="Success", output={"summary": "Latency dropped."}, confidence=0.95),
    }
    synth_out = run_synthesis(state, llm=fake_llm)  # type: ignore[arg-type]
    state = {
        **state,
        "final_output": synth_out["final_output"],
        "execution_trace": state["execution_trace"] + synth_out["execution_trace"],
    }

    assert state["final_output"] == "Q4 latency improved by 18%."
    assert state["execution_trace"][-1]["synthesized_subtasks"] == 2

    # 4. Delivery
    deliv_out = delivery_node(state)
    assert deliv_out["execution_trace"][0]["node"] == "delivery"
    assert deliv_out["execution_trace"][0]["has_final_output"] is True
    assert deliv_out["execution_trace"][0]["completed_count"] == 2
