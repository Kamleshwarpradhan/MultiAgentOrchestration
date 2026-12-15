from __future__ import annotations

from collections import defaultdict

from orchestrator.memory import WorkingMemoryStore
from orchestrator.state import ExecutionPlan, SpecialistType, Subtask, SubtaskResult


class FakeRedisClient:
    """Minimal in-memory Redis double supporting String, Hash, List, TTL, and Delete."""

    def __init__(self) -> None:
        self.strings: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = defaultdict(dict)
        self.lists: dict[str, list[str]] = defaultdict(list)
        self.ttls: dict[str, int] = {}

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.strings[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def get(self, key: str) -> str | None:
        return self.strings.get(key)

    def expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = seconds
        return True

    def hset(self, key: str, field: str, value: str) -> int:
        is_new = 1 if field not in self.hashes[key] else 0
        self.hashes[key][field] = value
        return is_new

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def rpush(self, key: str, value: str) -> int:
        self.lists[key].append(value)
        return len(self.lists[key])

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.lists.get(key, [])
        if end == -1:
            return list(items[start:])
        return list(items[start : end + 1])

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            found = False
            if key in self.strings:
                del self.strings[key]
                found = True
            if key in self.hashes:
                del self.hashes[key]
                found = True
            if key in self.lists:
                del self.lists[key]
                found = True
            self.ttls.pop(key, None)
            if found:
                removed += 1
        return removed


def _sample_plan() -> ExecutionPlan:
    return ExecutionPlan(
        goal_summary="Query DB and write summary",
        subtasks=[
            Subtask(
                id="t1",
                description="Query metrics",
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=["metrics"],
                expected_output_format=["json"],
                estimated_complexity="low",
            ),
            Subtask(
                id="t2",
                description="Write summary",
                assigned_specialist=SpecialistType.WRITING,
                dependencies=["t1"],
                required_input=["t1 output"],
                expected_output_format=["markdown"],
                estimated_complexity="low",
            ),
        ],
    )


def test_working_memory_lifecycle_and_ttl() -> None:
    redis_double = FakeRedisClient()
    store = WorkingMemoryStore(client=redis_double, ttl_seconds=1800)

    store.init_task("task-1", "alice", "Analyze metrics")
    plan = _sample_plan()
    store.save_plan("task-1", plan)

    assert store.get_plan("task-1") == plan
    assert redis_double.ttls["working:task-1:meta"] == 1800
    assert redis_double.ttls["working:task-1:plan"] == 1800

    # Two parallel specialists write to the same Redis Hash safely
    r1 = SubtaskResult(subtask_id="t1", status="Success", output={"rows": 4}, confidence=0.95)
    r2 = SubtaskResult(subtask_id="t2", status="Success", output={"summary": "OK"}, confidence=0.91)
    store.save_subtask_result("task-1", r1)
    store.save_subtask_result("task-1", r2)

    subtasks = store.get_subtask_results("task-1")
    assert set(subtasks.keys()) == {"t1", "t2"}
    assert subtasks["t1"].output == {"rows": 4}

    store.save_intermediate("task-1", "raw_metrics", [{"value": 98.2}])
    assert store.get_intermediate("task-1") == {"raw_metrics": [{"value": 98.2}]}

    store.append_error("task-1", "web_search", "Timeout 5s")
    store.append_error("task-1", "reviewer", "Missing chart")
    errors = store.get_errors("task-1")
    assert [e["source"] for e in errors] == ["web_search", "reviewer"]

    snapshot = store.get_snapshot("task-1")
    assert snapshot["meta"]["user_id"] == "alice"
    assert snapshot["plan"] == plan
    assert len(snapshot["subtasks"]) == 2
    assert len(snapshot["errors"]) == 2

    # Clear removes all 5 keys for task-1 without touching task-2
    store.init_task("task-2", "bob", "Other task")
    deleted = store.clear("task-1")
    assert deleted == 5
    assert store.get_plan("task-1") is None
    assert store.get_subtask_results("task-1") == {}
    assert store.get_snapshot("task-2")["meta"]["user_id"] == "bob"


def test_get_snapshot_without_init_still_returns_dict() -> None:
    store = WorkingMemoryStore(client=FakeRedisClient())
    store.append_error("task-orphan", "intake", "Validation error")

    snapshot = store.get_snapshot("task-orphan")
    assert snapshot["meta"] is None
    assert snapshot["plan"] is None
    assert len(snapshot["errors"]) == 1
