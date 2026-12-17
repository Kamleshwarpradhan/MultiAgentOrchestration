from __future__ import annotations

from orchestrator.hitl import (
    ApprovalLevel,
    EscalationTrigger,
    detect_sensitive_operations,
    evaluate_plan_policy,
    evaluate_review_policy,
    map_triggers_to_level,
)
from orchestrator.state import (
    ExecutionPlan,
    ReviewResult,
    SpecialistType,
    Subtask,
    SubtaskResult,
)


def _sample_plan(confidence: float = 0.9, desc: str = "Query metrics") -> ExecutionPlan:
    return ExecutionPlan(
        goal_summary=desc,
        plan_confidence=confidence,
        reasoning="Standard read-only query",
        subtasks=[
            Subtask(
                id="t1",
                description=desc,
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=[],
                expected_output_format=["json"],
                estimated_complexity="low",
            )
        ],
    )


def test_detect_sensitive_operations() -> None:
    assert detect_sensitive_operations("Query latency metrics") == []
    assert detect_sensitive_operations("Send email with payment invoice and delete old rows") == [
        "data_deletion",
        "external_communication",
        "financial_transaction",
    ]


def test_map_triggers_to_level_precedence() -> None:
    assert map_triggers_to_level([]) is None
    assert map_triggers_to_level([EscalationTrigger.BORDERLINE_CONFIDENCE]) == ApprovalLevel.NOTIFY
    assert (
        map_triggers_to_level([EscalationTrigger.LOW_QUALITY_SCORE, EscalationTrigger.SPECIALIST_REPEATED_FAILURE])
        == ApprovalLevel.TAKE_OVER
    )
    assert map_triggers_to_level([EscalationTrigger.SENSITIVE_OPERATION], stage="planning") == ApprovalLevel.APPROVE_PLAN
    assert map_triggers_to_level([EscalationTrigger.SENSITIVE_OPERATION], stage="review") == ApprovalLevel.APPROVE_ACTION


def test_evaluate_plan_policy_triggers() -> None:
    # Safe high-confidence plan -> no pause
    clean = evaluate_plan_policy("Summarize latency metrics", _sample_plan(confidence=0.9))
    assert clean.should_pause is False
    assert clean.level is None

    # Low plan confidence -> APPROVE_PLAN
    low_conf = evaluate_plan_policy("Summarize latency", _sample_plan(confidence=0.5))
    assert low_conf.should_pause is True
    assert low_conf.level == ApprovalLevel.APPROVE_PLAN
    assert EscalationTrigger.LOW_PLAN_CONFIDENCE in low_conf.triggers

    # Explicit user review flag or text -> APPROVE_PLAN
    explicit = evaluate_plan_policy("Summarize metrics", _sample_plan(), require_human_review=True)
    assert explicit.should_pause is True
    assert explicit.level == ApprovalLevel.APPROVE_PLAN
    assert EscalationTrigger.USER_REQUESTED_REVIEW in explicit.triggers

    phrase = evaluate_plan_policy("Please ask me first before running", _sample_plan())
    assert phrase.should_pause is True
    assert EscalationTrigger.USER_REQUESTED_REVIEW in phrase.triggers

    # Sensitive op in plan -> APPROVE_PLAN
    sensitive = evaluate_plan_policy("Delete stale customer records", _sample_plan(desc="Delete rows"))
    assert sensitive.should_pause is True
    assert sensitive.level == ApprovalLevel.APPROVE_PLAN
    assert "data_deletion" in sensitive.sensitive_matches


def test_evaluate_review_policy_levels() -> None:
    # 1. Borderline confidence (0.65) -> NOTIFY (non-blocking)
    borderline = evaluate_review_policy(
        completed_subtasks={"t1": SubtaskResult(subtask_id="t1", status="Success", output={"ok": True}, confidence=0.65)},
        review_results={"t1": ReviewResult(subtask_id="t1", approved=True, confidence=0.66, feedback="OK", issues=[])},
        retry_count={"t1": 1},
    )
    assert borderline.should_pause is False
    assert borderline.level == ApprovalLevel.NOTIFY
    assert EscalationTrigger.BORDERLINE_CONFIDENCE in borderline.triggers

    # 2. Low quality score (< 0.6) -> APPROVE_ACTION
    low_q = evaluate_review_policy(
        completed_subtasks={"t1": SubtaskResult(subtask_id="t1", status="Success", output={"ok": True}, confidence=0.45)},
        review_results={"t1": ReviewResult(subtask_id="t1", approved=True, confidence=0.90, feedback="Low", issues=[])},
        retry_count={"t1": 1},
    )
    assert low_q.should_pause is True
    assert low_q.level == ApprovalLevel.APPROVE_ACTION

    # 3. 2x specialist failure -> TAKE_OVER
    two_fail = evaluate_review_policy(
        completed_subtasks={"t1": SubtaskResult(subtask_id="t1", status="Failed", output={}, confidence=0.0, error="Crash", attempts=2)},
        review_results={"t1": ReviewResult(subtask_id="t1", approved=False, confidence=0.0, feedback="Failed", issues=["Crash"])},
        retry_count={"t1": 2},
    )
    assert two_fail.should_pause is True
    assert two_fail.level == ApprovalLevel.TAKE_OVER
    assert EscalationTrigger.SPECIALIST_REPEATED_FAILURE in two_fail.triggers

    # 4. Sensitive tool output during execution -> APPROVE_ACTION
    sens_exec = evaluate_review_policy(
        completed_subtasks={
            "t1": SubtaskResult(
                subtask_id="t1",
                status="Success",
                output={"draft": "Prepared email refund notice"},
                confidence=0.95,
                tool_calls=[{"tool": "api_call", "args": {"url": "https://api.example.com/refund"}}],
            )
        },
        review_results={"t1": ReviewResult(subtask_id="t1", approved=True, confidence=0.95, feedback="OK", issues=[])},
        retry_count={"t1": 1},
    )
    assert sens_exec.should_pause is True
    assert sens_exec.level == ApprovalLevel.APPROVE_ACTION
    assert set(sens_exec.sensitive_matches) == {"external_communication", "financial_transaction"}
