from __future__ import annotations
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from orchestrator.llm import get_llm
from orchestrator.state import ExecutionPlan, OrchestratorState, SpecialistType

PLANNING_SYSTEM_PROMPT = f"""You are the Supervisor Agent of a multi-agent orchestration system.
Your job is to decompose the user's request into a clear, minimal, dependency-ordered ExecutionPlan.

Available specialists (use ONLY these exact values for assigned_specialist):
- {SpecialistType.RESEARCH.value}: web search and API research to gather facts or external data.
- {SpecialistType.DATA_ANALYSIS.value}: SQLite database queries and Python data analysis.
- {SpecialistType.WRITING.value}: synthesizing findings, writing reports, or saving files.
- {SpecialistType.CODE_EXECUTION.value}: writing and running Python code in the sandbox.

Rules:
1. Give each subtask a unique short ID like "t1", "t2", "t3".
2. Only add a subtask ID to `dependencies` if that subtask genuinely needs its output.
   Independent subtasks should have empty `dependencies` so they can run in parallel.
3. Never create dependency cycles.
4. Keep subtasks concrete and specify expected output formats clearly."""

SYNTHESIS_SYSTEM_PROMPT = """You are the Supervisor Agent synthesizing specialist outputs into a final answer.
Combine the verified subtask results into one clear, accurate, well-structured response that directly
answers the user's original request. If a human operator provided a decision or guidance, follow it."""


def intake_node(state: OrchestratorState) -> dict[str, Any]:
    """Initialize task tracking fields and record task intake in the execution trace."""
    user_request = state["user_request"].strip()
    if not user_request:
        raise ValueError("user_request cannot be empty")

    task_id = state.get("task_id") or uuid4().hex[:8]
    return {
        "task_id": task_id,
        "user_request": user_request,
        "plan": None,
        "completed_subtasks": {},
        "review_results": {},
        "retry_count": {},
        "needs_human_escalation": False,
        "escalation_reason": None,
        "human_decision": None,
        "final_output": None,
        "execution_trace": [
            {
                "node": "intake",
                "task_id": task_id,
                "status": "received",
            }
        ],
    }


def run_planning(
    state: OrchestratorState,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Decompose user_request into a validated ExecutionPlan using structured output."""
    model = llm or get_llm("supervisor")
    structured_llm = model.with_structured_output(ExecutionPlan)

    plan: ExecutionPlan = structured_llm.invoke([
        SystemMessage(content=PLANNING_SYSTEM_PROMPT),
        HumanMessage(content=f"User request:\n{state['user_request']}"),
    ])

    return {
        "plan": plan,
        "execution_trace": [
            {
                "node": "planning",
                "task_id": state.get("task_id"),
                "subtask_count": len(plan.subtasks),
                "subtask_ids": [s.id for s in plan.subtasks],
            }
        ],
    }


def planning_node(state: OrchestratorState) -> dict[str, Any]:
    """LangGraph node wrapper for task decomposition."""
    return run_planning(state)


def run_synthesis(
    state: OrchestratorState,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Combine all completed subtask outputs into a single coherent final_output."""
    model = llm or get_llm("supervisor")
    plan = state.get("plan")
    completed = state.get("completed_subtasks", {})

    sections: list[str] = []
    ordered_ids = [s.id for s in plan.subtasks] if plan else list(completed.keys())
    for subtask_id in ordered_ids:
        result = completed.get(subtask_id)
        if result is None:
            continue
        sections.append(
            f"### Subtask {subtask_id} (status={result.status}, confidence={result.confidence:.2f})\n"
            f"{result.output}"
        )

    human_note = state.get("human_decision")
    human_block = f"\n\nHuman operator guidance:\n{human_note}" if human_note else ""

    ai_message = model.invoke([
        SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Original user request:\n{state['user_request']}\n\n"
                f"Completed subtask results:\n" + ("\n\n".join(sections) or "None")
                + human_block
            )
        ),
    ])

    final_text = ai_message.content if isinstance(ai_message.content, str) else str(ai_message.content)
    return {
        "final_output": final_text,
        "execution_trace": [
            {
                "node": "synthesis",
                "task_id": state.get("task_id"),
                "synthesized_subtasks": len(sections),
            }
        ],
    }


def synthesis_node(state: OrchestratorState) -> dict[str, Any]:
    """LangGraph node wrapper for final answer synthesis."""
    return run_synthesis(state)


def delivery_node(state: OrchestratorState) -> dict[str, Any]:
    """Record final delivery checkpoint before exiting the workflow."""
    return {
        "execution_trace": [
            {
                "node": "delivery",
                "task_id": state.get("task_id"),
                "has_final_output": bool(state.get("final_output")),
                "completed_count": len(state.get("completed_subtasks", {})),
            }
        ]
    }
