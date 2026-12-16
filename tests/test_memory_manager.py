from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

from orchestrator.memory import (
    ConsolidatedMemory,
    LongTermMemoryStore,
    MemoryCategory,
    MemoryManager,
    MemoryRecord,
)


class _TopicEF(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "mgr_test_ef"

    def __call__(self, input: Documents) -> Embeddings:
        vecs: Embeddings = []
        for doc in input:
            t = doc.lower()
            if "sqlite" in t or "latency" in t:
                vecs.append([1.0, 0.0, 0.0])
            elif "bullet" in t or "markdown" in t:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return vecs


class _FakeConsolidatorStructured:
    def __init__(self, summary: str) -> None:
        self._summary = summary

    def invoke(self, _messages: list) -> ConsolidatedMemory:
        return ConsolidatedMemory(summary=self._summary, worked=True)


class _FakeConsolidatorLLM:
    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema: type) -> _FakeConsolidatorStructured:
        assert schema is ConsolidatedMemory
        self.calls += 1
        return _FakeConsolidatorStructured("Consolidated: SQLite metrics table tracks latency_ms.")


def _new_manager() -> tuple[LongTermMemoryStore, MemoryManager]:
    store = LongTermMemoryStore(
        client=chromadb.EphemeralClient(),
        collection_name=f"mgr_mem_{uuid4().hex[:8]}",
        embedding_function=_TopicEF(),
    )
    return store, MemoryManager(
        store,
        half_life_days=30.0,
        min_importance=0.2,
        consolidation_threshold=0.85,
    )


def test_effective_score_decay_and_record_access() -> None:
    store, mgr = _new_manager()
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)

    fresh = MemoryRecord(
        id="m_fresh",
        user_id="alice",
        task_id="t1",
        category=MemoryCategory.DOMAIN_FACT,
        content="SQLite metrics table tracks latency_ms.",
        importance=1.0,
        last_accessed_at=now.isoformat(),
    )
    thirty_days_old = MemoryRecord(
        id="m_old",
        user_id="alice",
        task_id="t0",
        category=MemoryCategory.DOMAIN_FACT,
        content="SQLite metrics table tracks latency.",
        importance=1.0,
        last_accessed_at=(now - timedelta(days=30)).isoformat(),
    )
    store.add_memories([fresh, thirty_days_old])

    assert mgr.compute_effective_score(fresh, now=now) == 1.0
    assert mgr.compute_effective_score(thirty_days_old, now=now) == 0.5

    updated = mgr.record_access("alice", ["m_old"], now=now)
    assert len(updated) == 1
    assert updated[0].access_count == 1
    assert updated[0].importance == 1.25


def test_retrieve_ranked_prioritizes_important_fresh_memories() -> None:
    store, mgr = _new_manager()
    now = datetime.now(timezone.utc)

    stale = MemoryRecord(
        id="stale",
        user_id="alice",
        task_id="t1",
        category=MemoryCategory.DOMAIN_FACT,
        content="SQLite latency note from 90 days ago",
        importance=1.0,
        last_accessed_at=(now - timedelta(days=90)).isoformat(),
    )
    important = MemoryRecord(
        id="important",
        user_id="alice",
        task_id="t2",
        category=MemoryCategory.DOMAIN_FACT,
        content="SQLite latency metrics table is authoritative",
        importance=3.0,
        last_accessed_at=now.isoformat(),
    )
    store.add_memories([stale, important])

    ranked = mgr.retrieve_ranked("alice", "SQLite latency", top_k=2, record_hit=True)
    assert [rec.id for rec, _ in ranked] == ["important", "stale"]

    # record_hit=True incremented access_count on both returned records
    stored = {r.id: r for r in store.get_user_memories("alice")}
    assert stored["important"].access_count == 1
    assert stored["important"].importance == 3.25


def test_decay_and_prune_removes_only_stale_low_importance() -> None:
    store, mgr = _new_manager()
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)

    stale_weak = MemoryRecord(
        id="weak",
        user_id="alice",
        task_id="t1",
        category=MemoryCategory.DOMAIN_FACT,
        content="Old forgotten note",
        importance=1.0,
        last_accessed_at=(now - timedelta(days=100)).isoformat(),  # 1.0 * 0.5^(100/30) ~= 0.099 < 0.2
    )
    stale_important = MemoryRecord(
        id="strong",
        user_id="alice",
        task_id="t2",
        category=MemoryCategory.DOMAIN_FACT,
        content="Important architecture rule",
        importance=4.0,
        last_accessed_at=(now - timedelta(days=100)).isoformat(),  # 4.0 * 0.099 ~= 0.397 >= 0.2
    )
    store.add_memories([stale_weak, stale_important])

    pruned = mgr.decay_and_prune("alice", now=now)
    assert pruned == ["weak"]
    assert [m.id for m in store.get_user_memories("alice")] == ["strong"]


def test_consolidate_user_memories_merges_cluster_and_skips_singleton() -> None:
    store, mgr = _new_manager()
    dup1 = MemoryRecord(
        id="d1",
        user_id="alice",
        task_id="t1",
        category=MemoryCategory.DOMAIN_FACT,
        content="SQLite metrics table stores latency",
        tools_used=["database_query"],
        importance=1.0,
        access_count=2,
    )
    dup2 = MemoryRecord(
        id="d2",
        user_id="alice",
        task_id="t2",
        category=MemoryCategory.DOMAIN_FACT,
        content="SQLite latency metrics live in metrics table",
        tools_used=["code_execution"],
        importance=1.5,
        access_count=1,
    )
    singleton = MemoryRecord(
        id="s1",
        user_id="alice",
        task_id="t3",
        category=MemoryCategory.USER_PREFERENCE,
        content="Alice prefers markdown bullets",
        tools_used=["file_write"],
    )
    store.add_memories([dup1, dup2, singleton])

    fake_llm = _FakeConsolidatorLLM()
    summary = mgr.consolidate_user_memories("alice", llm=fake_llm)  # type: ignore[arg-type]

    assert summary["merged_clusters"] == 1
    assert summary["removed_count"] == 2
    assert len(summary["created_ids"]) == 1
    assert fake_llm.calls == 1

    remaining = store.get_user_memories("alice")
    assert len(remaining) == 2  # merged record + singleton
    merged = next(r for r in remaining if r.id == summary["created_ids"][0])
    assert merged.content == "Consolidated: SQLite metrics table tracks latency_ms."
    assert merged.tools_used == ["code_execution", "database_query"]
    assert merged.importance == 1.75
    assert merged.access_count == 3
