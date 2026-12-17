from __future__ import annotations

import json
import re

from orchestrator.config import settings
from orchestrator.hitl.schemas import (
    ApprovalLevel,
    EscalationTrigger,
    PolicyEvaluation,
)
from orchestrator.state import ExecutionPlan, ReviewResult, SubtaskResult

SENSITIVE_PATTERNS: dict[str, re.Pattern[str]] = {
    "financial_transaction": re.compile(
        r"\b(pay|payment|transfer|wire|refund|invoice|charge|purchase|billing)\b",
        re.IGNORECASE,
    ),
    "data_deletion": re.compile(
        r"\b(delete|drop\s+table|truncate|erase|wipe|purge|remove\s+all)\b",
        re.IGNORECASE,
    ),
    "external_communication": re.compile(
        r"\b(send\s+email|email|slack|sms|publish|tweet|webhook|notify\s+users)\b",
        re.IGNORECASE,
    ),
}

LEVEL_PRIORITY: dict[ApprovalLevel, int] = {
    ApprovalLevel.NOTIFY: 1,
    ApprovalLevel.APPROVE_ACTION: 2,
    ApprovalLevel.APPROVE_PLAN: 3,
    ApprovalLevel.TAKE_OVER: 4,
}


def detect_sensitive_operations(text: str) -> list[str]:
    """Return sorted sensitive operation categories matched in `text`."""
    matches = [
        label for label, pattern in SENSITIVE_PATTERNS.items()
        if pattern.search(text)
    ]
    return sorted(matches)


def map_triggers_to_level(
    triggers: list[EscalationTrigger],
    stage: str = "review",
) -> ApprovalLevel | None:
    """Map a list of active EscalationTriggers to the highest-severity ApprovalLevel.

    Mapping rules:
    - SPECIALIST_REPEATED_FAILURE                  -> TAKE_OVER
    - USER_REQUESTED_REVIEW / LOW_PLAN_CONFIDENCE -> APPROVE_PLAN
    - SENSITIVE_OPERATION                          -> APPROVE_PLAN (at planning) or APPROVE_ACTION (at review)
    - LOW_QUALITY_SCORE                            -> APPROVE_ACTION
    - BORDERLINE_CONFIDENCE                        -> NOTIFY (non-blocking alert)
    """
    if not triggers:
        return None

    levels: list[ApprovalLevel] = []
    for trigger in triggers:
        if trigger == EscalationTrigger.SPECIALIST_REPEATED_FAILURE:
            levels.append(ApprovalLevel.TAKE_OVER)
        elif trigger in (
            EscalationTrigger.USER_REQUESTED_REVIEW,
            EscalationTrigger.LOW_PLAN_CONFIDENCE,
        ):
            levels.append(ApprovalLevel.APPROVE_PLAN)
        elif trigger == EscalationTrigger.SENSITIVE_OPERATION:
            levels.append(
                ApprovalLevel.APPROVE_PLAN if stage == "planning" else ApprovalLevel.APPROVE_ACTION
            )
        elif trigger == EscalationTrigger.LOW_QUALITY_SCORE:
            levels.append(ApprovalLevel.APPROVE_ACTION)
        else:
            levels.append(ApprovalLevel.NOTIFY)

    return max(levels, key=lambda lvl: LEVEL_PRIORITY[lvl])


def evaluate_plan_policy(
    user_request: str,
    plan: ExecutionPlan,
    require_human_review: bool = False,
) -> PolicyEvaluation:
    """Check pre-execution triggers right after planning (before specialists run)."""
    triggers: list[EscalationTrigger] = []
    reasons: list[str] = []

    if require_human_review or re.search(
        r"\b(human\s+review|ask\s+me\s+first|require\s+approval)\b",
        user_request,
        re.I,
    ):
        triggers.append(EscalationTrigger.USER_REQUESTED_REVIEW)
        reasons.append("User explicitly requested human review before execution.")

    if plan.plan_confidence < settings.plan_confidence_threshold:
        triggers.append(EscalationTrigger.LOW_PLAN_CONFIDENCE)
        reasons.append(
            f"Supervisor plan confidence ({plan.plan_confidence:.2f}) is below "
            f"threshold ({settings.plan_confidence_threshold:.2f})."
        )

    plan_text = " ".join([user_request, plan.goal_summary, *(s.description for s in plan.subtasks)])
    sensitive = detect_sensitive_operations(plan_text)
    if sensitive:
        triggers.append(EscalationTrigger.SENSITIVE_OPERATION)
        reasons.append(f"Sensitive operation(s) detected in plan: {', '.join(sensitive)}.")

    level = map_triggers_to_level(triggers, stage="planning")
    return PolicyEvaluation(
        should_pause=level is not None and level != ApprovalLevel.NOTIFY,
        level=level,
        triggers=triggers,
        reasons=reasons,
        sensitive_matches=sensitive,
    )


def evaluate_review_policy(
    completed_subtasks: dict[str, SubtaskResult],
    review_results: dict[str, ReviewResult],
    retry_count: dict[str, int],
) -> PolicyEvaluation:
    """Check post-specialist triggers (2x failure, quality score < threshold, borderline notify, sensitive tools)."""
    triggers: list[EscalationTrigger] = []
    reasons: list[str] = []

    for subtask_id, rev in review_results.items():
        res = completed_subtasks.get(subtask_id)
        attempts = retry_count.get(subtask_id, res.attempts if res else 1)
        eff_conf = min(res.confidence, rev.confidence) if res else rev.confidence

        if res and res.status == "Failed" and attempts >= 2:
            triggers.append(EscalationTrigger.SPECIALIST_REPEATED_FAILURE)
            reasons.append(f"Subtask {subtask_id} failed {attempts} times ({res.error or 'error'}).")
        elif not rev.approved and attempts >= settings.max_retries:
            triggers.append(EscalationTrigger.SPECIALIST_REPEATED_FAILURE)
            reasons.append(f"Subtask {subtask_id} did not pass review after {attempts} attempts.")
        elif rev.approved and eff_conf < settings.confidence_threshold:
            triggers.append(EscalationTrigger.LOW_QUALITY_SCORE)
            reasons.append(
                f"Subtask {subtask_id} quality confidence ({eff_conf:.2f}) is below "
                f"threshold ({settings.confidence_threshold:.2f})."
            )
        elif rev.approved and eff_conf < settings.confidence_threshold + 0.10:
            triggers.append(EscalationTrigger.BORDERLINE_CONFIDENCE)
            reasons.append(
                f"Subtask {subtask_id} confidence ({eff_conf:.2f}) is borderline; notifying operator."
            )

    action_texts: list[str] = []
    for res in completed_subtasks.values():
        action_texts.append(json.dumps(res.tool_calls, default=str))
        action_texts.append(json.dumps(res.output, default=str))

    sensitive = detect_sensitive_operations(" ".join(action_texts)) if action_texts else []
    if sensitive:
        triggers.append(EscalationTrigger.SENSITIVE_OPERATION)
        reasons.append(f"Sensitive operation(s) detected in execution: {', '.join(sensitive)}.")

    level = map_triggers_to_level(triggers, stage="review")
    return PolicyEvaluation(
        should_pause=level is not None and level != ApprovalLevel.NOTIFY,
        level=level,
        triggers=triggers,
        reasons=reasons,
        sensitive_matches=sensitive,
    )
