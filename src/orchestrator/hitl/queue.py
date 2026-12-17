from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Callable

from orchestrator.hitl.schemas import (
    ApprovalItem,
    ApprovalLevel,
    HumanAction,
    PolicyEvaluation,
)
from orchestrator.memory.long_term import LongTermMemoryStore
from orchestrator.state import OrchestratorState


class ApprovalQueueStore:
    """Thread-safe queue holding pending approvals, non-blocking notifications, and chat logs."""

    def __init__(self, on_notify: Callable[[ApprovalItem], None] | None = None) -> None:
        self._items: dict[str, ApprovalItem] = {}
        self._lock = threading.Lock()
        self._on_notify = on_notify

    def push(self, item: ApprovalItem) -> ApprovalItem:
        """Enqueue a new ApprovalItem (marks NOTIFY items as 'notified', others 'pending')."""
        status = "notified" if item.level == ApprovalLevel.NOTIFY else "pending"
        stored = item.model_copy(update={"status": status})
        with self._lock:
            self._items[stored.review_id] = stored
        if self._on_notify is not None:
            self._on_notify(stored)
        return stored

    def get(self, review_id: str) -> ApprovalItem | None:
        """Return a single ApprovalItem by `review_id`, or None if not found."""
        with self._lock:
            return self._items.get(review_id)

    def find_pending(self, task_id: str, stage: str) -> ApprovalItem | None:
        """Return an existing pending ApprovalItem for `(task_id, stage)` to keep interrupt() replay-safe."""
        with self._lock:
            for item in self._items.values():
                if item.task_id == task_id and item.stage == stage and item.status == "pending":
                    return item
        return None

    def list_items(
        self,
        status: str | None = None,
        user_id: str | None = None,
    ) -> list[ApprovalItem]:
        """List queue items (optionally filtered by status and/or user_id), newest first."""
        with self._lock:
            items_list = list(self._items.values())

        if status is not None:
            items_list = [item for item in items_list if item.status == status]
        if user_id is not None:
            items_list = [item for item in items_list if item.user_id == user_id]

        return sorted(items_list, key=lambda item: item.created_at, reverse=True)

    def append_chat(self, review_id: str, role: str, message: str) -> ApprovalItem:
        """Append a clarifying Q&A message (`role`: 'human' or 'agent') to `chat_history`."""
        with self._lock:
            item = self._items.get(review_id)
            if item is None:
                raise KeyError(f"Unknown review_id: {review_id}")

            new_history = [
                *item.chat_history,
                {
                    "role": role,
                    "message": message,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
            ]
            updated = item.model_copy(update={"chat_history": new_history})
            self._items[review_id] = updated
            return updated

    def resolve(
        self,
        review_id: str,
        action: HumanAction,
        note: str | None = None,
    ) -> ApprovalItem:
        """Mark an ApprovalItem as 'resolved' with the human operator's chosen action and note."""
        with self._lock:
            item = self._items.get(review_id)
            if item is None:
                raise KeyError(f"Unknown review_id: {review_id}")

            updated = item.model_copy(
                update={
                    "status": "resolved",
                    "human_action": action,
                    "human_note": note,
                    "resolved_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._items[review_id] = updated
            return updated


def build_approval_item(
    state: OrchestratorState,
    evaluation: PolicyEvaluation,
    stage: str,
    proposed_action: str,
    agent_reasoning: str = "",
    current_step: dict[str, Any] | None = None,
    long_term_memory: LongTermMemoryStore | None = None,
) -> ApprovalItem:
    """Package full task context, memories, and past similar decisions into an ApprovalItem."""
    user_id = state.get("user_id") or "default_user"
    plan = state.get("plan")
    completed = state.get("completed_subtasks", {})

    past_decisions: list[dict[str, Any]] = []
    if long_term_memory is not None:
        hits = long_term_memory.query_memories(
            user_id=user_id,
            query=f"human decision {state['user_request']} {proposed_action}",
            top_k=3,
        )
        past_decisions = [
            {"content": rec.content, "worked": rec.worked, "similarity": round(sim, 3)}
            for rec, sim in hits
            if "human" in rec.content.lower() or rec.task_id != state.get("task_id")
        ]

    return ApprovalItem(
        task_id=state.get("task_id", ""),
        user_id=user_id,
        level=evaluation.level or ApprovalLevel.APPROVE_ACTION,
        triggers=evaluation.triggers,
        reasons=evaluation.reasons,
        stage="planning" if stage == "planning" else "review",
        user_request=state["user_request"],
        plan=plan.model_dump() if plan else None,
        completed_subtasks={sid: res.model_dump() for sid, res in completed.items()},
        current_step=current_step,
        proposed_action=proposed_action,
        agent_reasoning=agent_reasoning,
        relevant_memories=list(state.get("retrieved_memories", [])),
        past_decisions=past_decisions,
    )
