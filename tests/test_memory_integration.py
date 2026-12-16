from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from langchain_core.messages import AIMessage

from orchestrator.agents.specialists import SpecialistOutput
from orchestrator.graph import build_graph
from orchestrator.memory import (
    ExtractedMemories,
    ExtractedMemoryItem,
    LongTermMemoryStore,
    MemoryCategory,
    WorkingMemoryStore,
)
from orchestrator.state import ExecutionPlan, ReviewResult, SpecialistType, Subtask
from orchestrator.tools import build_default_registry


class _FakeRedis:
    def __init__(self) -> None:
        self.strings: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = defaultdict(dict)
        self.lists: dict[str, list[str]] = defaultdict(list)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.strings[key] = value
        return True

    def get(self, key: str) -> str | None:
        return self.strings.get(key)

    def expire(self, key: str, seconds: int) -> bool:
        return True

    def hset(self, key: str, field: str, value: str) -> int:
        self.hashes[key][field] = value
        return 1

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def rpush(self, key: str, value: str) -> int:
        self.lists[key].append(value)
        return len(self.lists[key])

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.lists.get(key, [])
        return list(items[start:]) if end == -1 else list(items[start : end + 1])

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            for bucket in (self.strings, self.hashes, self.lists):
                if key in bucket:
                    del bucket[key]
                    removed += 1
        return removed


class _KeywordEF(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "mem_int_test"

    def __call__(self, input: Documents) -> Embeddings:
        return [
            [1.0 if "latency" in doc.lower() or "metrics" in doc.lower() else 0.2, 1.0]
            for doc in input
        ]


class _StructuredStub:
    def __init__(self, fn) -> None:
        self._fn = fn

    def invoke(self, messages: list) -> Any:
        return self._fn(messages)


class _MemoryAwareSupervisorLLM:
    def __init__(self, plan: ExecutionPlan, extracted: ExtractedMemories) -> None:
        self._plan = plan
        self._extracted = extracted
        self.planning_prompts: list[str] = []

    def with_structured_output(self, schema: type) -> _StructuredStub:
        if schema is ExecutionPlan:
            def _plan(messages: list) -> ExecutionPlan:
                self.planning_prompts.append(str(messages[-1].content))
                return self._plan

            return _StructuredStub(_plan)
        if schema is ExtractedMemories:
            return _StructuredStub(lambda _m: self._extracted)
        raise AssertionError(f"Unexpected schema: {schema}")

    def invoke(self, _messages: list) -> AIMessage:
        return AIMessage(content="Final synthesized summary.")


class _SpyWorkingMemory(WorkingMemoryStore):
    """Records snapshots and clear calls while delegating to WorkingMemoryStore."""

    def __init__(self, client: Any) -> None:
        super().__init__(client=client)
        self.snapshots_before_clear: list[dict[str, Any]] = []
        self.cleared_tasks: list[str] = []

    def clear(self, task_id: str) -> int:
        self.snapshots_before_clear.append(self.get_snapshot(task_id))
        self.cleared_tasks.append(task_id)
        return super().clear(task_id)


class _RetrySpecialistLLM:
    def __init__(self) -> None:
        self.calls = 0

    def bind_tools(self, _tools: list) -> "_RetrySpecialistLLM":
        return self

    def invoke(self, _messages: list) -> AIMessage:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("Transient SQLite lock")
        return AIMessage(content="Recovered query.")

    def with_structured_output(self, _schema: type) -> _StructuredStub:
        return _StructuredStub(
            lambda _m: SpecialistOutput(summary="Avg latency 109ms", details="98.2 and 120.5", confidence=0.92)
        )


def test_graph_syncs_working_memory_and_learns_across_runs(tmp_path: Path) -> None:
    redis_client = _FakeRedis()
    working_mem = _SpyWorkingMemory(client=redis_client)
    long_term_mem = LongTermMemoryStore(
        client=chromadb.EphemeralClient(),
        collection_name=f"int_mem_{uuid4().hex[:8]}",
        embedding_function=_KeywordEF(),
    )

    plan = ExecutionPlan(
        goal_summary="Query latency metrics",
        subtasks=[
            Subtask(
                id="t1",
                description="Query metrics",
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=[],
                expected_output_format=["summary"],
                estimated_complexity="low",
            )
        ],
    )
    extracted = ExtractedMemories(
        items=[
            ExtractedMemoryItem(
                category=MemoryCategory.DOMAIN_FACT,
                content="SQLite `metrics` table holds latency_ms readings.",
                worked=True,
            ),
            ExtractedMemoryItem(
                category=MemoryCategory.USER_PREFERENCE,
                content="Alice prefers concise bullet summaries.",
                worked=True,
            ),
        ]
    )

    sup_llm = _MemoryAwareSupervisorLLM(plan, extracted)
    rev_llm = type(
        "Rev",
        (),
        {
            "with_structured_output": lambda _self, _s: _StructuredStub(
                lambda _m: ReviewResult(subtask_id="t1", approved=True, confidence=0.93, feedback="OK", issues=[])
            )
        },
    )()

    app = build_graph(
        registry=build_default_registry(sandbox_dir=tmp_path),
        supervisor_llm=sup_llm,  # type: ignore[arg-type]
        specialist_llm=_RetrySpecialistLLM(),  # type: ignore[arg-type]
        reviewer_llm=rev_llm,  # type: ignore[arg-type]
        working_memory=working_mem,
        long_term_memory=long_term_mem,
    )

    # Run 1: populates working memory (including failure error), saves long-term memories, clears Redis
    res1 = app.invoke(
        {"user_request": "Analyze latency metrics", "user_id": "alice", "task_id": "run-1"},
        config={"configurable": {"thread_id": "mem-1"}},
    )
    assert res1["final_output"] == "Final synthesized summary."
    assert len(working_mem.cleared_tasks) == 1
    snap = working_mem.snapshots_before_clear[0]
    assert snap["plan"] == plan
    assert len(snap["errors"]) == 1
    assert "Transient SQLite lock" in snap["errors"][0]["message"]
    assert working_mem.get_plan("run-1") is None  # Cleared on delivery

    stored = long_term_mem.get_user_memories("alice")
    assert len(stored) == 2

    # Run 2: planning automatically retrieves Alice's memories from Run 1
    res2 = app.invoke(
        {"user_request": "Compare latency metrics this week", "user_id": "alice", "task_id": "run-2"},
        config={"configurable": {"thread_id": "mem-2"}},
    )
    assert len(res2["retrieved_memories"]) == 2
    assert "SQLite `metrics` table holds latency_ms readings." in sup_llm.planning_prompts[1]
    assert "Alice prefers concise bullet summaries." in sup_llm.planning_prompts[1]
