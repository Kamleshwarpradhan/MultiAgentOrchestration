from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from orchestrator.config import settings
from orchestrator.hitl.policy import evaluate_review_policy
from orchestrator.hitl.queue import ApprovalQueueStore, build_approval_item
from orchestrator.hitl.schemas import ApprovalLevel
from orchestrator.llm import get_llm
from orchestrator.memory.long_term import LongTermMemoryStore
from orchestrator.state import (
    OrchestratorState,
    ReviewResult,
    Subtask,
    SubtaskResult,
)

REVIEWER_SYSTEM_PROMPT = """You are the Reviewer Agent validating specialist outputs.
Check whether the specialist's output accurately fulfills the subtask description and
matches the expected output format.

Be strict on missing requirements or fabricated claims:
- Set approved=True only if the output is complete and usable by downstream tasks.
- Set approved=False with clear, actionable feedback and specific issues if anything is missing or wrong.
- Provide an honest confidence score from 0.0 to 1.0."""


def review_subtask(
    subtask: Subtask,
    result: SubtaskResult,
    user_request: str,
    llm: BaseChatModel | None = None,
) -> ReviewResult:
    """Validate one specialist SubtaskResult and return a structured ReviewResult."""
    # 1. Fast-path: no need to spend an LLM call if execution already crashed
    if result.status == "Failed":
        reason = result.error or "Subtask execution failed"
        return ReviewResult(
            subtask_id=subtask.id,
            approved=False,
            confidence=0.0,
            feedback=f"Execution failed ({reason}). Try a different approach.",
            issues=[reason],
        )

    # 2. Ask the Reviewer LLM to evaluate the specialist's output
    model = llm or get_llm("reviewer")
    structured_llm = model.with_structured_output(ReviewResult)

    human_prompt = (
        f"Original user request: {user_request}\n\n"
        f"Subtask ID: {subtask.id}\n"
        f"Subtask description: {subtask.description}\n"
        f"Expected output format: {subtask.expected_output_format}\n\n"
        f"Specialist self-reported confidence: {result.confidence:.2f}\n"
        f"Tool calls made: {len(result.tool_calls)}\n"
        f"Specialist output:\n{json.dumps(result.output, indent=2)}"
    )

    review: ReviewResult = structured_llm.invoke([
        SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ])

    # Ensure subtask_id matches exactly even if the LLM altered casing/formatting
    return review.model_copy(update={"subtask_id": subtask.id})

def run_review(
    state: OrchestratorState,
    llm: BaseChatModel | None = None,
    approval_queue: ApprovalQueueStore | None = None,
    long_term_memory: LongTermMemoryStore | None = None,
) -> dict[str, Any]:
    """Review newly completed or retried subtasks and evaluate escalation policy."""
    plan = state.get("plan")
    completed = state.get("completed_subtasks", {})
    existing_reviews = state.get("review_results", {})
    retry_counts = state.get("retry_count", {})

    subtasks_by_id = {s.id: s for s in plan.subtasks} if plan else {}

    new_reviews: dict[str, ReviewResult] = {}
    for subtask_id, result in completed.items():
        prev = existing_reviews.get(subtask_id)
        if prev and prev.approved:
            continue
        subtask = subtasks_by_id.get(subtask_id)
        if not subtask:
            continue
        new_reviews[subtask_id] = review_subtask(subtask, result, state["user_request"], llm=llm)

    # Evaluate Phase 3 policy against only newly reviewed subtasks (+ existing failed/retried ones)
    evaluation = evaluate_review_policy(completed, new_reviews, retry_counts)

    if evaluation.level == ApprovalLevel.NOTIFY and approval_queue is not None:
        notify_item = build_approval_item(
            state={**state, "review_results": {**existing_reviews, **new_reviews}},
            evaluation=evaluation,
            stage="review",
            proposed_action="Continue execution (borderline confidence notification)",
            agent_reasoning="; ".join(evaluation.reasons),
            long_term_memory=long_term_memory,
        )
        approval_queue.push(notify_item)

    needs_escalation = evaluation.should_pause
    escalation_reason = "; ".join(evaluation.reasons) if needs_escalation else None

    return {
        "review_results": new_reviews,
        "needs_human_escalation": needs_escalation,
        "escalation_reason": escalation_reason,
        "execution_trace": [
            {
                "node": "review",
                "reviewed_ids": list(new_reviews.keys()),
                "needs_human_escalation": needs_escalation,
                "approval_level": evaluation.level.value if evaluation.level else None,
            }
        ],
    }

def reviewer_node(state: OrchestratorState) -> dict[str, Any]:
    """LangGraph node wrapper for output review."""
    return run_review(state)