from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class ApprovalLevel(str, Enum):
    NOTIFY = "notify"
    APPROVE_ACTION = "approve_action"
    APPROVE_PLAN = "approve_plan"
    TAKE_OVER = "take_over"


class EscalationTrigger(str, Enum):
    LOW_PLAN_CONFIDENCE = "low_plan_confidence"
    SPECIALIST_REPEATED_FAILURE = "specialist_repeated_failure"
    SENSITIVE_OPERATION = "sensitive_operation"
    LOW_QUALITY_SCORE = "low_quality_score"
    USER_REQUESTED_REVIEW = "user_requested_review"
    BORDERLINE_CONFIDENCE = "borderline_confidence"


class HumanAction(str, Enum):
    APPROVE = "approve"
    MODIFY = "modify"
    REJECT = "reject"
    TAKE_OVER = "take_over"


class PolicyEvaluation(BaseModel):
    """Result of checking escalation triggers at planning or review time."""

    should_pause: bool = False
    level: ApprovalLevel | None = None
    triggers: list[EscalationTrigger] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    sensitive_matches: list[str] = Field(default_factory=list)


class ApprovalItem(BaseModel):
    """Full context packet pushed to the approval queue and shown in the Review UI."""

    review_id: str = Field(default_factory=lambda: uuid4().hex[:10])
    task_id: str
    user_id: str
    level: ApprovalLevel
    triggers: list[EscalationTrigger]
    reasons: list[str]
    stage: Literal["planning", "review"]
    user_request: str
    plan: dict[str, Any] | None = None
    completed_subtasks: dict[str, Any] = Field(default_factory=dict)
    current_step: dict[str, Any] | None = None
    proposed_action: str
    agent_reasoning: str = ""
    relevant_memories: list[dict[str, Any]] = Field(default_factory=list)
    past_decisions: list[dict[str, Any]] = Field(default_factory=list)
    status: Literal["pending", "notified", "resolved"] = "pending"
    human_action: HumanAction | None = None
    human_note: str | None = None
    chat_history: list[dict[str, str]] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    resolved_at: str | None = None