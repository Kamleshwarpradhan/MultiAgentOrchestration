from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import redis

from orchestrator.config import settings
from orchestrator.state import ExecutionPlan, SubtaskResult


class WorkingMemoryStore:
    """Task-scoped working memory backed by Redis (plan, subtasks, intermediate, errors)."""

    def __init__(
        self,
        client: Any | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        self._client = client or redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
        )
        self._ttl = ttl_seconds or settings.working_memory_ttl_seconds

    def _keys(self, task_id: str) -> dict[str, str]:
        prefix = f"working:{task_id}"
        return {
            "meta": f"{prefix}:meta",
            "plan": f"{prefix}:plan",
            "subtasks": f"{prefix}:subtasks",
            "intermediate": f"{prefix}:intermediate",
            "errors": f"{prefix}:errors",
        }

    def _touch_ttl(self, key: str) -> None:
        self._client.expire(key, self._ttl)

    def init_task(self, task_id: str, user_id: str, user_request: str) -> None:
        """Initialize task metadata in working memory and set TTL."""
        meta_key = self._keys(task_id)["meta"]
        payload = json.dumps({
            "task_id": task_id,
            "user_id": user_id,
            "user_request": user_request,
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        self._client.set(meta_key, payload, ex=self._ttl)

    def save_subtask_result(self, task_id: str, result: SubtaskResult) -> None:
        """Atomically store one specialist's SubtaskResult under its subtask_id field."""
        subtasks_key = self._keys(task_id)["subtasks"]
        self._client.hset(subtasks_key, result.subtask_id, result.model_dump_json())
        self._touch_ttl(subtasks_key)
    
    def save_plan(self, task_id: str, plan: ExecutionPlan) -> None:
        """Store the supervisor's ExecutionPlan in Redis under `working:{task_id}:plan`.

        Why: Lets any specialist, reviewer, or UI inspect the current plan without passing
        huge objects across process boundaries, with a TTL so stale plans auto-expire.
        """
        plan_key = self._keys(task_id)["plan"]
        self._client.set(plan_key, plan.model_dump_json(), ex=self._ttl)

    def get_plan(self, task_id: str) -> ExecutionPlan | None:
        """Read and deserialize the ExecutionPlan for `task_id` from Redis (or None if missing)."""
        raw = self._client.get(self._keys(task_id)["plan"])
        if not raw:
            return None
        return ExecutionPlan.model_validate_json(raw)

    def get_subtask_results(self, task_id: str) -> dict[str, SubtaskResult]:
        """Fetch all completed SubtaskResults stored in the `working:{task_id}:subtasks` Redis Hash.

        Returns a dict mapping `subtask_id -> SubtaskResult` so downstream tasks or the UI
        can read outputs produced by parallel specialists.
        """
        raw_map = self._client.hgetall(self._keys(task_id)["subtasks"])
        return {k: SubtaskResult.model_validate_json(v) for k, v in raw_map.items()}

    def save_intermediate(self, task_id: str, key: str, value: Any) -> None:
        """Write a shared scratchpad entry (`key -> value`) into `working:{task_id}:intermediate`.

        Why: Agents can drop partial notes or temporary findings here for sibling agents
        during the same task run.
        """
        inter_key = self._keys(task_id)["intermediate"]
        self._client.hset(inter_key, key, json.dumps(value, default=str))
        self._touch_ttl(inter_key)

    def get_intermediate(self, task_id: str) -> dict[str, Any]:
        """Read all intermediate scratchpad entries for `task_id` and JSON-decode each value."""
        raw_map = self._client.hgetall(self._keys(task_id)["intermediate"])
        return {k: json.loads(v) for k, v in raw_map.items()}

    def append_error(self, task_id: str, source: str, message: str) -> None:
        """Atomically append an error event onto the `working:{task_id}:errors` Redis List.

        Why: Using `RPUSH` ensures concurrent specialists never overwrite each other's errors.
        """
        payload = {
            "source": source,
            "message": message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        err_key = self._keys(task_id)["errors"]
        self._client.rpush(err_key, json.dumps(payload))
        self._touch_ttl(err_key)

    def get_errors(self, task_id: str) -> list[dict[str, Any]]:
        """Return all error events logged during `task_id` in chronological order."""
        items = self._client.lrange(self._keys(task_id)["errors"],0,-1)
        return [json.loads(item) for item in items]

    def get_snapshot(self, task_id: str) -> dict[str, Any]:
        """Return a complete view of working memory (`meta`, `plan`, `subtasks`, `intermediate`, `errors`).

        Useful for debugging, UI dashboards, or handing off full task context to a reviewer/human.
        """
        raw_meta = self._client.get(self._keys(task_id)["meta"])
        meta = json.loads(raw_meta) if raw_meta else None
        return {
            "meta": meta,
            "plan": self.get_plan(task_id),
            "subtasks": self.get_subtask_results(task_id),
            "intermediate": self.get_intermediate(task_id),
            "errors": self.get_errors(task_id),
        }

    def clear(self, task_id: str) -> int:
        """Delete all working memory keys for `task_id` once the task completes.

        Returns the number of Redis keys removed.
        """
        return int(self._client.delete(*self._keys(task_id).values()))
    