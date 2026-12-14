from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from orchestrator.config import settings
from orchestrator.llm import get_llm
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
) -> dict[str, Any]:
    """Review newly completed or retried subtasks and decide if escalation is needed."""
    plan = state.get("plan")
    completed = state.get("completed_subtasks", {})
    existing_reviews = state.get("review_results", {})
    retry_counts = state.get("retry_count", {})

    # TODO 1: Build `subtasks_by_id = {s.id: s for s in plan.subtasks}` (if `plan` exists, else `{}`).
    if plan:
        subtasks_by_id = {s.id: s for s in plan.subtasks}
    else:
        subtasks_by_id = {}
    # TODO 2: Create `new_reviews: dict[str, ReviewResult] = {}` and loop over `subtask_id, result`
    #         in `completed.items()`:
    #         - Skip `subtask_id` if it already has an approved review in `existing_reviews`
    #           (`prev = existing_reviews.get(subtask_id); if prev and prev.approved: continue`).
    #           (Why? An approved task won't re-run, whereas a previously rejected task WAS retried
    #            and MUST be re-reviewed!)
    #         - Look up `subtask = subtasks_by_id.get(subtask_id)` (skip if None).
    #         - Call `new_reviews[subtask_id] = review_subtask(subtask, result, state["user_request"], llm=llm)`.

    new_reviews: dict[str,ReviewResult] = {}
    for subtask_id,result in completed.items():
        prev = existing_reviews.get(subtask_id)
        if prev and prev.approved:
            continue
        subtask = subtasks_by_id.get(subtask_id)
        if not subtask:
            continue
        new_reviews[subtask_id] = review_subtask(subtask, result, state["user_request"], llm=llm)
    # TODO 3: Merge `all_reviews = {**existing_reviews, **new_reviews}` and evaluate escalation
    #         across `new_reviews`:
    #         - `needs_escalation = False`, `escalation_reasons: list[str] = []`
    #         - For each `sid, rev` in `new_reviews.items()`:
    #             * `res = completed[sid]`
    #             * `eff_conf = min(res.confidence, rev.confidence)`
    #             * `attempts = retry_counts.get(sid, res.attempts)`
    #             * If `not rev.approved and attempts >= settings.max_retries`:
    #                   set `needs_escalation = True` and append reason (retries exhausted)
    #             * Elif `rev.approved and eff_conf < settings.confidence_threshold`:
    #                   set `needs_escalation = True` and append reason (low confidence)

    all_reviews = {**existing_reviews,**new_reviews}
    needs_escalation = False
    escalation_reasons: list[str] = []

    for subtask_id,review in new_reviews.items():
        result = completed[subtask_id]
        effective_confidence = min(result.confidence,review.confidence)
        attempts = retry_counts.get(subtask_id,result.attempts)
        if not review.approved and attempts >= settings.max_retries:
            needs_escalation = True
            escalation_reasons.append(f"Subtask {subtask_id} retries exhausted")
        elif review.approved and effective_confidence < settings.confidence_threshold:
            needs_escalation = True
            escalation_reasons.append(f"Subtask {subtask_id} low confidence")
    # TODO 4: Return partial state dict:
    #         {
    #             "review_results": new_reviews,
    #             "needs_human_escalation": needs_escalation,
    #             "escalation_reason": "; ".join(escalation_reasons) if escalation_reasons else None,
    #             "execution_trace": [{"node": "review", "reviewed_ids": list(new_reviews.keys()), "needs_human_escalation": needs_escalation}],
    #         }
    return {
        "review_results": new_reviews,
        "needs_human_escalation": needs_escalation,
        "escalation_reason": "; ".join(escalation_reasons) if escalation_reasons else None,
        "execution_trace": [
            {
                "node": "review",
                "reviewed_ids": list(new_reviews.keys()),
                "needs_human_escalation": needs_escalation,
            }
        ],
    }

def reviewer_node(state: OrchestratorState) -> dict[str, Any]:
    """LangGraph node wrapper for output review."""
    return run_review(state)