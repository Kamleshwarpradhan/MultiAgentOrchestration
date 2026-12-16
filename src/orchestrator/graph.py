from __future__ import annotations
from orchestrator.memory.long_term import LongTermMemoryStore
from orchestrator.memory.working import WorkingMemoryStore
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from orchestrator.agents.reviewer import run_review
from orchestrator.agents.specialists import make_specialist_node
from orchestrator.agents.supervisor import (
    intake_node,
    run_delivery,
    run_planning,
    run_synthesis,
)
from orchestrator.config import settings
from orchestrator.state import OrchestratorState, ReviewResult, Subtask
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


def _build_escalation_context(state: OrchestratorState) -> dict[str, Any]:
    """Assemble clear evidence and a recommended action for the human operator."""
    completed = state.get("completed_subtasks", {})
    reviews = state.get("review_results", {})
    retry_counts = state.get("retry_count", {})

    subtask_cards: list[dict[str, Any]] = []
    has_failure_or_rejection = False
    flagged_ids: list[str] = []

    for sid, result in completed.items():
        review = reviews.get(sid)
        rev_conf = review.confidence if review else 0.0
        approved = review.approved if review else False
        eff_conf = min(result.confidence, rev_conf)
        is_flagged = (not approved) or (eff_conf < settings.confidence_threshold)
        if is_flagged:
            flagged_ids.append(sid)
        if result.status == "Failed" or not approved:
            has_failure_or_rejection = True

        subtask_cards.append({
            "subtask_id": sid,
            "status": result.status,
            "attempts": retry_counts.get(sid, result.attempts),
            "specialist_confidence": result.confidence,
            "reviewer_confidence": rev_conf,
            "reviewer_approved": approved,
            "output": result.output,
            "error": result.error,
            "reviewer_feedback": review.feedback if review else "",
            "reviewer_issues": review.issues if review else [],
            "flagged": is_flagged,
        })

    if has_failure_or_rejection:
        recommended_action = "retry"
        recommendation_reason = (
            "At least one subtask failed or was rejected after max retries. "
            "Choose 'retry' with clearer instructions if fixable, or 'reject' to stop."
        )
    else:
        recommended_action = "approve"
        recommendation_reason = (
            "All completed subtasks passed review checks, but confidence is below threshold "
            f"({settings.confidence_threshold:.2f}). Inspect outputs: 'approve' if acceptable, "
            "'retry' with guidance to improve, or 'reject' to abort."
        )

    return {
        "task_id": state.get("task_id"),
        "user_request": state.get("user_request"),
        "reason": state.get("escalation_reason"),
        "flagged_subtasks": flagged_ids,
        "subtasks": subtask_cards,
        "recommended_action": recommended_action,
        "recommendation_reason": recommendation_reason,
        "options": {
            "approve": "Accept current outputs and continue (remaining subtasks or synthesis).",
            "retry": "Re-run flagged subtask(s) with your feedback (e.g. 'retry: include exact numbers').",
            "reject": "Stop the task safely without generating an unverified final answer.",
        },
    }


def _parse_human_decision(raw: Any) -> tuple[str, str]:
    """Normalize dict or CLI string input into (action, note)."""
    if isinstance(raw, dict):
        action = str(raw.get("action", "approve")).strip().lower()
        note = str(raw.get("note") or raw.get("feedback") or "").strip()
        if action == "abort":
            action = "reject"
        if action not in {"approve", "retry", "reject"}:
            action = "approve"
        return action, note

    text = str(raw or "").strip()
    lowered = text.lower()
    for prefix, normalized in (
        ("retry", "retry"),
        ("reject", "reject"),
        ("abort", "reject"),
        ("approve", "approve"),
    ):
        if lowered == prefix:
            return normalized, ""
        if lowered.startswith(f"{prefix}:") or lowered.startswith(f"{prefix} "):
            note = text[len(prefix):].lstrip(": ").strip()
            return normalized, note

    return "approve", text


def human_escalation_node(state: OrchestratorState) -> dict[str, Any]:
    """Pause execution for human operator decision and prepare state for the chosen branch."""
    context = _build_escalation_context(state)
    raw_decision = interrupt(context)
    action, note = _parse_human_decision(raw_decision)

    completed = state.get("completed_subtasks", {})
    reviews = state.get("review_results", {})
    flagged_ids = context["flagged_subtasks"] or list(completed.keys())

    if action == "reject":
        reason_text = note or state.get("escalation_reason") or "Rejected by human operator."
        return {
            "human_decision": f"REJECTED: {reason_text}",
            "needs_human_escalation": False,
            "escalation_reason": None,
            "final_output": f"Task stopped by human operator: {reason_text}",
            "execution_trace": [{"node": "human_escalation", "action": "reject", "note": reason_text}],
        }

    if action == "retry":
        feedback_text = note or "Human operator requested a retry with clearer, verified results."
        updated_reviews: dict[str, ReviewResult] = {}
        updated_retries: dict[str, int] = {}
        for sid in flagged_ids:
            prev_rev = reviews.get(sid)
            updated_reviews[sid] = ReviewResult(
                subtask_id=sid,
                approved=False,
                confidence=prev_rev.confidence if prev_rev else 0.0,
                feedback=feedback_text,
                issues=prev_rev.issues if prev_rev else ["Human operator requested retry"],
            )
            # Grant one fresh attempt below settings.max_retries
            updated_retries[sid] = max(0, settings.max_retries - 1)

        return {
            "human_decision": f"RETRY: {feedback_text}",
            "needs_human_escalation": False,
            "escalation_reason": None,
            "review_results": updated_reviews,
            "retry_count": updated_retries,
            "execution_trace": [
                {
                    "node": "human_escalation",
                    "action": "retry",
                    "subtask_ids": flagged_ids,
                    "note": feedback_text,
                }
            ],
        }

    # action == "approve"
    approved_reviews: dict[str, ReviewResult] = {}
    for sid in flagged_ids:
        prev_rev = reviews.get(sid)
        approved_reviews[sid] = ReviewResult(
            subtask_id=sid,
            approved=True,
            confidence=max(settings.confidence_threshold, prev_rev.confidence if prev_rev else 0.6),
            feedback=note or "Approved by human operator.",
            issues=[],
        )

    return {
        "human_decision": note or "Approved by human operator.",
        "needs_human_escalation": False,
        "escalation_reason": None,
        "review_results": approved_reviews,
        "execution_trace": [{"node": "human_escalation", "action": "approve", "note": note}],
    }


def _route_after_human(state: OrchestratorState) -> list[Send] | str:
    """Route after human escalation: abort to delivery, retry/next wave, or synthesis."""
    if str(state.get("human_decision") or "").startswith("REJECTED:"):
        return "delivery"

    next_tasks = _get_subtasks_to_dispatch(state)
    if next_tasks:
        return [Send("specialist", {**state, "subtask": s}) for s in next_tasks]

    return "synthesis"


def build_graph(
    registry: ToolRegistry | None = None,
    supervisor_llm: BaseChatModel | None = None,
    specialist_llm: BaseChatModel | None = None,
    reviewer_llm: BaseChatModel | None = None,
    working_memory: WorkingMemoryStore | None = None,
    long_term_memory: LongTermMemoryStore | None = None,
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
    graph.add_node("intake", lambda s: intake_node(s, working_memory=working_memory))
    graph.add_node(
        "planning",
        lambda s: run_planning(
            s,
            llm=supervisor_llm,
            long_term_memory=long_term_memory,
            working_memory=working_memory,
        ),
    )
    graph.add_node(
        "specialist",
        make_specialist_node(tool_registry, llm=specialist_llm, working_memory=working_memory),
    )
    graph.add_node("review", lambda s: run_review(s, llm=reviewer_llm))
    graph.add_node("human_escalation", human_escalation_node)
    graph.add_node("synthesis", lambda s: run_synthesis(s, llm=supervisor_llm))
    graph.add_node(
        "delivery",
        lambda s: run_delivery(
            s,
            long_term_memory=long_term_memory,
            working_memory=working_memory,
            llm=supervisor_llm,
        ),
    )
    
    # Wire edges:
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "planning")
    graph.add_conditional_edges("planning", _dispatch_from_plan,["specialist", "synthesis"])
    graph.add_edge("specialist", "review")
    graph.add_conditional_edges("review", _route_after_review, ["human_escalation", "specialist", "synthesis"])
    graph.add_conditional_edges("human_escalation", _route_after_human, ["specialist", "synthesis", "delivery"])
    graph.add_edge("synthesis", "delivery")
    graph.add_edge("delivery", END)
    
    # Return `graph.compile(checkpointer=memory)`
    return graph.compile(checkpointer=memory)