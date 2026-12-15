from __future__ import annotations

from uuid import uuid4

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

from orchestrator.memory import (
    ExtractedMemories,
    ExtractedMemoryItem,
    LongTermMemoryStore,
    MemoryCategory,
    MemoryRecord,
    extract_memories_from_task,
)
from orchestrator.state import (
    ExecutionPlan,
    OrchestratorState,
    ReviewResult,
    SpecialistType,
    Subtask,
    SubtaskResult,
)


class KeywordEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic offline embedding function for ChromaDB unit tests."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "keyword_test"

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for doc in input:
            text = doc.lower()
            vectors.append([
                1.0 if ("latency" in text or "sqlite" in text or "metric" in text) else 0.0,
                1.0 if ("bullet" in text or "markdown" in text or "concise" in text) else 0.0,
                1.0 if ("python" in text or "sandbox" in text or "code" in text) else 0.0,
                0.5,
            ])
        return vectors


class FakeStructuredExtractor:
    def __init__(self, output: ExtractedMemories) -> None:
        self._output = output

    def invoke(self, messages: list) -> ExtractedMemories:
        self.last_messages = messages
        return self._output


class FakeMemoryLLM:
    def __init__(self, output: ExtractedMemories) -> None:
        self._output = output

    def with_structured_output(self, schema: type[ExtractedMemories]) -> FakeStructuredExtractor:
        assert schema is ExtractedMemories
        return FakeStructuredExtractor(self._output)


def _new_store() -> LongTermMemoryStore:
    return LongTermMemoryStore(
        client=chromadb.EphemeralClient(),
        collection_name=f"test_mem_{uuid4().hex[:8]}",
        embedding_function=KeywordEmbeddingFunction(),
    )


def test_add_query_and_user_isolation() -> None:
    store = _new_store()

    m1 = MemoryRecord(
        id="m1",
        user_id="alice",
        task_id="task-1",
        category=MemoryCategory.DOMAIN_FACT,
        content="SQLite metrics table tracks latency_ms and accuracy.",
        plan_summary="Query metrics table",
        tools_used=["database_query"],
        worked=True,
    )
    m2 = MemoryRecord(
        id="m2",
        user_id="alice",
        task_id="task-1",
        category=MemoryCategory.USER_PREFERENCE,
        content="Alice prefers concise markdown bullets.",
        plan_summary="Write summary",
        tools_used=["file_write"],
        worked=True,
    )
    m3 = MemoryRecord(
        id="m3",
        user_id="bob",
        task_id="task-2",
        category=MemoryCategory.DOMAIN_FACT,
        content="Bob's SQLite latency metrics live in another workspace.",
        tools_used=["database_query"],
    )

    assert store.add_memories([m1, m2, m3]) == ["m1", "m2", "m3"]

    # Query scoped to alice ranks latency fact first and excludes bob
    hits = store.query_memories("alice", "Check server latency metric", top_k=5)
    assert [rec.id for rec, _ in hits] == ["m1", "m2"]
    assert hits[0][0].tools_used == ["database_query"]
    assert hits[0][1] > hits[1][1]

    # Category filter returns only USER_PREFERENCE for alice
    pref_hits = store.query_memories(
        "alice", "formatting", top_k=5, category=MemoryCategory.USER_PREFERENCE
    )
    assert [rec.id for rec, _ in pref_hits] == ["m2"]

    # Empty user returns [] cleanly without Chroma errors
    assert store.query_memories("charlie", "anything") == []


def test_get_and_delete_user_memories() -> None:
    store = _new_store()
    m1 = MemoryRecord(
        id="m1", user_id="alice", task_id="t1", category=MemoryCategory.TASK_OUTCOME, content="Outcome 1"
    )
    m2 = MemoryRecord(
        id="m2", user_id="alice", task_id="t2", category=MemoryCategory.DOMAIN_FACT, content="Fact 2"
    )
    m3 = MemoryRecord(
        id="m3", user_id="bob", task_id="t3", category=MemoryCategory.DOMAIN_FACT, content="Bob fact"
    )
    store.add_memories([m1, m2, m3])

    assert {m.id for m in store.get_user_memories("alice")} == {"m1", "m2"}

    # Bob cannot delete Alice's memory ID
    assert store.delete_user_memories("bob", memory_id="m1") == 0
    assert len(store.get_user_memories("alice")) == 2

    # Alice deletes one specific memory
    assert store.delete_user_memories("alice", memory_id="m1") == 1
    assert [m.id for m in store.get_user_memories("alice")] == ["m2"]

    # Alice deletes remaining memories; second call returns 0 cleanly
    assert store.delete_user_memories("alice") == 1
    assert store.delete_user_memories("alice") == 0
    assert [m.id for m in store.get_user_memories("bob")] == ["m3"]


def test_extract_memories_from_task_serializes_state_and_tools() -> None:
    plan = ExecutionPlan(
        goal_summary="Query SQLite metrics and summarize in markdown",
        subtasks=[
            Subtask(
                id="t1",
                description="Query metrics",
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=[],
                expected_output_format=["json"],
                estimated_complexity="low",
            )
        ],
    )
    state: OrchestratorState = {
        "task_id": "task-99",
        "user_request": "Summarize Q4 latency metrics as bullets",
        "plan": plan,
        "completed_subtasks": {
            "t1": SubtaskResult(
                subtask_id="t1",
                status="Success",
                output={"summary": "Avg latency 109.3ms"},
                confidence=0.94,
                tool_calls=[{"tool": "database_query", "args": {"query": "SELECT * FROM metrics"}}],
            )
        },
        "review_results": {
            "t1": ReviewResult(
                subtask_id="t1", approved=True, confidence=0.95, feedback="Good", issues=[]
            )
        },
        "retry_count": {"t1": 1},
        "needs_human_escalation": False,
        "escalation_reason": None,
        "human_decision": None,
        "final_output": "- Avg latency: 109.3ms",
        "execution_trace": [],
    }

    fake_llm = FakeMemoryLLM(
        ExtractedMemories(
            items=[
                ExtractedMemoryItem(
                    category=MemoryCategory.DOMAIN_FACT,
                    content="SQLite table `metrics` stores latency_ms.",
                    worked=True,
                ),
                ExtractedMemoryItem(
                    category=MemoryCategory.USER_PREFERENCE,
                    content="User prefers bulleted summaries.",
                    worked=True,
                ),
            ]
        )
    )

    records = extract_memories_from_task(state, user_id="alice", llm=fake_llm)  # type: ignore[arg-type]
    assert len(records) == 2
    assert all(r.user_id == "alice" and r.task_id == "task-99" for r in records)
    assert records[0].plan_summary == "Query SQLite metrics and summarize in markdown"
    assert records[0].tools_used == ["database_query"]

    # Confirm extracted records round-trip into ChromaDB
    store = _new_store()
    store.add_memories(records)
    assert len(store.get_user_memories("alice")) == 2
