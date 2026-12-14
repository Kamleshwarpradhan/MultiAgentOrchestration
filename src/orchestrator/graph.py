from __future__ import annotations
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from orchestrator.agents.reviewer import run_review
from orchestrator.agents.specialists import make_specialist_node
from orchestrator.agents.supervisor import (
    delivery_node,
    intake_node,
    run_planning,
    run_synthesis,
)
from orchestrator.config import settings
from orchestrator.state import OrchestratorState, Subtask
from orchestrator.tools import ToolRegistry, build_default_registry


def _get_subtasks_to_dispatch(state: OrchestratorState) -> list[Subtask]:
    """Return subtasks needing retry, or the next wave whose dependencies are approved."""
    plan = state.get("plan")
    if not plan or not plan.subtasks:
        return []

    reviews = state.get("review_results", {})
    retry_counts = state.get("retry_count", {})

    # 1. Priority: retry any subtask that was rejected/failed and still has retries left
    retries_needed: list[Subtask] = []
    for subtask in plan.subtasks:
        rev = reviews.get(subtask.id)
        attempts = retry_counts.get(subtask.id, 0)
        if rev is not None and not rev.approved and attempts < settings.max_retries:
            retries_needed.append(subtask)

    if retries_needed:
        return retries_needed

    # 2. Otherwise: find all subtasks not yet approved whose dependencies are ALL approved
    approved_ids = {sid for sid, rev in reviews.items() if rev.approved}
    ready_wave: list[Subtask] = []
    for subtask in plan.subtasks:
        if subtask.id in approved_ids:
            continue
        if all(dep_id in approved_ids for dep_id in subtask.dependencies):
            ready_wave.append(subtask)

    return ready_wave


def _dispatch_from_plan(state: OrchestratorState) -> list[Send] | str:
    """Conditional edge after planning: send Wave 1 subtasks or skip to synthesis."""

    ready_wave = _get_subtasks_to_dispatch(state)

    if ready_wave:
        return [Send("specialist", {**state, "subtask": s}) for s in ready_wave]
    
    return "synthesis"


def _route_after_review(state: OrchestratorState) -> list[Send] | str:
    """Conditional edge after review: escalate, retry/next-wave, or synthesize."""

    if state.get("needs_human_escalation"):
        return "human_escalation"

    next_tasks = _get_subtasks_to_dispatch(state)
    if next_tasks:
        return [Send("specialist", {**state, "subtask": s}) for s in next_tasks]
    
    return "synthesis"


def human_escalation_node(state: OrchestratorState) -> dict[str, Any]:
    """Pause execution for human operator decision when confidence is low or retries fail."""

    decision = interrupt({
                "task_id": state.get("task_id"),
                "reason": state.get("escalation_reason"),
                "completed_subtasks": {k: v.model_dump() for k, v in state.get("completed_subtasks", {}).items()},
            })

    return {
        "human_decision": str(decision),
        "needs_human_escalation": False,
        "execution_trace": [{"node": "human_escalation", "decision": str(decision)}],
    }


def build_graph(
    registry: ToolRegistry | None = None,
    supervisor_llm: BaseChatModel | None = None,
    specialist_llm: BaseChatModel | None = None,
    reviewer_llm: BaseChatModel | None = None,
    checkpointer: Any = None,
):
    """Wire all layers into a compiled LangGraph StateGraph."""
    tool_registry = registry or build_default_registry()
    if checkpointer is not None:
        memory = checkpointer
    else:
        serde = JsonPlusSerializer(
            allowed_msgpack_modules=[
                ("orchestrator.state", "SpecialistType"),
                ("orchestrator.state", "Subtask"),
                ("orchestrator.state", "ExecutionPlan"),
                ("orchestrator.state", "SubtaskResult"),
                ("orchestrator.state", "ReviewResult"),
            ]
        )
        memory = MemorySaver(serde=serde)

    graph = StateGraph(OrchestratorState)

    # Add nodes:
    graph.add_node("intake", intake_node)
    graph.add_node("planning", lambda s: run_planning(s, llm=supervisor_llm))
    graph.add_node("specialist", make_specialist_node(tool_registry, llm=specialist_llm))
    graph.add_node("review", lambda s: run_review(s, llm=reviewer_llm))
    graph.add_node("human_escalation", human_escalation_node)
    graph.add_node("synthesis", lambda s: run_synthesis(s, llm=supervisor_llm))
    graph.add_node("delivery", delivery_node)
    
    # Wire edges:
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "planning")
    graph.add_conditional_edges("planning", _dispatch_from_plan,["specialist", "synthesis"])
    graph.add_edge("specialist", "review")
    graph.add_conditional_edges("review", _route_after_review,["human_escalation","specialist","synthesis"])
    graph.add_edge("human_escalation", "synthesis")
    graph.add_edge("synthesis", "delivery")
    graph.add_edge("delivery", END)
    
    # Return `graph.compile(checkpointer=memory)`
    return graph.compile(checkpointer=memory)