from __future__ import annotations

from uuid import uuid4

import chromadb
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

from orchestrator.hitl import (
    ApprovalItem,
    ApprovalLevel,
    ApprovalQueueStore,
    EscalationTrigger,
    HumanAction,
    PolicyEvaluation,
    build_approval_item,
)
from orchestrator.memory import LongTermMemoryStore, MemoryCategory, MemoryRecord
from orchestrator.state import (
    ExecutionPlan,
    OrchestratorState,
    SpecialistType,
    Subtask,
    SubtaskResult,
)


class _QueueTestEF(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "queue_test_ef"

    def __call__(self, input: Documents) -> Embeddings:
        return [[1.0 if "delete" in d.lower() else 0.2, 1.0] for d in input]


def test_approval_queue_lifecycle_chat_and_resolve() -> None:
    notified: list[str] = []
    queue = ApprovalQueueStore(on_notify=lambda item: notified.append(item.review_id))

    notify_item = ApprovalItem(
        review_id="rev-notify",
        task_id="t-1",
        user_id="alice",
        level=ApprovalLevel.NOTIFY,
        triggers=[EscalationTrigger.BORDERLINE_CONFIDENCE],
        reasons=["Confidence 0.65 is borderline"],
        stage="review",
        user_request="Summarize metrics",
        proposed_action="Proceed with synthesis",
        created_at="2026-12-17T10:00:00+00:00",
    )
    pending_item = ApprovalItem(
        review_id="rev-pend",
        task_id="t-2",
        user_id="alice",
        level=ApprovalLevel.APPROVE_PLAN,
        triggers=[EscalationTrigger.LOW_PLAN_CONFIDENCE],
        reasons=["Plan confidence 0.50"],
        stage="planning",
        user_request="Delete old metrics",
        proposed_action="Execute 1-step deletion plan",
        created_at="2026-12-17T10:05:00+00:00",
    )
    bob_item = ApprovalItem(
        review_id="rev-bob",
        task_id="t-3",
        user_id="bob",
        level=ApprovalLevel.TAKE_OVER,
        triggers=[EscalationTrigger.SPECIALIST_REPEATED_FAILURE],
        reasons=["Failed twice"],
        stage="review",
        user_request="Run report",
        proposed_action="Human takeover required",
        created_at="2026-12-17T10:03:00+00:00",
    )

    p1 = queue.push(notify_item)
    p2 = queue.push(pending_item)
    queue.push(bob_item)

    assert p1.status == "notified"
    assert p2.status == "pending"
    assert notified == ["rev-notify", "rev-pend", "rev-bob"]

    assert queue.get("rev-pend") is not None
    assert queue.get("missing") is None

    # Ordered newest first and filtered cleanly
    all_alice = queue.list_items(user_id="alice")
    assert [i.review_id for i in all_alice] == ["rev-pend", "rev-notify"]
    assert [i.review_id for i in queue.list_items(status="pending")] == ["rev-pend", "rev-bob"]

    # Clarifying chat appends messages without dropping previous entries
    queue.append_chat("rev-pend", "human", "Which table will be deleted?")
    after_chat = queue.append_chat("rev-pend", "agent", "Only temporary metrics_tmp rows.")
    assert len(after_chat.chat_history) == 2
    assert after_chat.chat_history[0]["role"] == "human"
    assert after_chat.chat_history[1]["message"] == "Only temporary metrics_tmp rows."

    # Resolve marks resolved + action + note
    resolved = queue.resolve("rev-pend", HumanAction.APPROVE, note="Proceed carefully")
    assert resolved.status == "resolved"
    assert resolved.human_action == HumanAction.APPROVE
    assert resolved.human_note == "Proceed carefully"
    assert resolved.resolved_at is not None

    with pytest.raises(KeyError):
        queue.append_chat("unknown", "human", "hi")
    with pytest.raises(KeyError):
        queue.resolve("unknown", HumanAction.REJECT)


def test_build_approval_item_packages_context_and_past_decisions() -> None:
    store = LongTermMemoryStore(
        client=chromadb.EphemeralClient(),
        collection_name=f"hitl_past_{uuid4().hex[:8]}",
        embedding_function=_QueueTestEF(),
    )
    store.add_memories([
        MemoryRecord(
            user_id="alice",
            task_id="old-task",
            category=MemoryCategory.TASK_OUTCOME,
            content="Human decision: rejected deleting metrics without backup.",
            worked=True,
        )
    ])

    plan = ExecutionPlan(
        goal_summary="Delete obsolete rows",
        plan_confidence=0.55,
        reasoning="User asked to clean old rows",
        subtasks=[
            Subtask(
                id="t1",
                description="Delete old metrics",
                assigned_specialist=SpecialistType.CODE_EXECUTION,
                dependencies=[],
                required_input=[],
                expected_output_format=["status"],
                estimated_complexity="medium",
            )
        ],
    )
    state: OrchestratorState = {
        "task_id": "new-task",
        "user_id": "alice",
        "retrieved_memories": [{"id": "m0", "content": "Backup first"}],
        "user_request": "Delete old metrics",
        "plan": plan,
        "completed_subtasks": {
            "t1": SubtaskResult(subtask_id="t1", status="Success", output={"summary": "Dry run"}, confidence=0.8)
        },
        "review_results": {},
        "retry_count": {},
        "needs_human_escalation": True,
        "require_human_review": False,
        "escalation_reason": "Sensitive deletion",
        "human_decision": None,
        "final_output": None,
        "execution_trace": [],
    }

    eval_res = PolicyEvaluation(
        should_pause=True,
        level=ApprovalLevel.APPROVE_PLAN,
        triggers=[EscalationTrigger.SENSITIVE_OPERATION],
        reasons=["Sensitive operation(s) detected: data_deletion"],
    )

    item = build_approval_item(
        state=state,
        evaluation=eval_res,
        stage="planning",
        proposed_action="Execute deletion plan",
        agent_reasoning=plan.reasoning,
        long_term_memory=store,
    )

    assert item.status == "pending"
    assert item.level == ApprovalLevel.APPROVE_PLAN
    assert item.plan is not None and item.plan["goal_summary"] == "Delete obsolete rows"
    assert "t1" in item.completed_subtasks
    assert len(item.relevant_memories) == 1
    assert len(item.past_decisions) == 1
    assert "rejected deleting metrics" in item.past_decisions[0]["content"]
