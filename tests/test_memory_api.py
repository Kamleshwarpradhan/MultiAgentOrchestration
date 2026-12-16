from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient

from orchestrator.api import create_app
from orchestrator.memory import (
    ConsolidatedMemory,
    LongTermMemoryStore,
    MemoryCategory,
    MemoryManager,
    MemoryRecord,
)


class _ApiTestEF(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "api_test_ef"

    def __call__(self, input: Documents) -> Embeddings:
        vecs: Embeddings = []
        for doc in input:
            t = doc.lower()
            if "latency" in t or "sqlite" in t:
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return vecs


class _FakeConsolidatedRunnable:
    def invoke(self, _messages: list) -> ConsolidatedMemory:
        return ConsolidatedMemory(summary="Consolidated: SQLite stores latency metrics.", worked=True)


class _FakeApiLLM:
    def with_structured_output(self, schema: type) -> _FakeConsolidatedRunnable:
        assert schema is ConsolidatedMemory
        return _FakeConsolidatedRunnable()


def _new_client() -> tuple[LongTermMemoryStore, TestClient]:
    store = LongTermMemoryStore(
        client=chromadb.EphemeralClient(),
        collection_name=f"api_mem_{uuid4().hex[:8]}",
        embedding_function=_ApiTestEF(),
    )
    manager = MemoryManager(store, half_life_days=30.0, min_importance=0.2, consolidation_threshold=0.85)
    app = create_app(store=store, manager=manager, llm=_FakeApiLLM())  # type: ignore[arg-type]
    return store, TestClient(app)


def test_memory_api_crud_search_consolidate_prune_and_delete() -> None:
    store, client = _new_client()

    assert client.get("/health").json() == {"status": "ok"}

    # 1. Create two similar domain facts + one user preference for alice
    r1 = client.post(
        "/memories/alice",
        json={"category": "domain_fact", "content": "SQLite metrics table tracks latency", "importance": 1.2},
    )
    assert r1.status_code == 201
    id1 = r1.json()["record"]["id"]

    r2 = client.post(
        "/memories/alice",
        json={"category": "domain_fact", "content": "SQLite latency metrics table", "importance": 1.5},
    )
    assert r2.status_code == 201

    r3 = client.post(
        "/memories/alice",
        json={"category": "user_preference", "content": "Prefers markdown tables"},
    )
    assert r3.status_code == 201
    id3 = r3.json()["record"]["id"]

    # Bob's memory must stay isolated
    client.post("/memories/bob", json={"category": "domain_fact", "content": "Bob's private note"})

    # 2. List & search & category filter
    listed = client.get("/memories/alice").json()
    assert listed["total"] == 3
    assert listed["counts_by_category"]["domain_fact"] == 2
    assert listed["counts_by_category"]["user_preference"] == 1

    searched = client.get("/memories/alice", params={"q": "latency"}).json()
    assert searched["memories"][0]["similarity"] is not None
    assert "sqlite" in searched["memories"][0]["record"]["content"].lower()

    prefs = client.get("/memories/alice", params={"category": "user_preference"}).json()
    assert prefs["total"] == 1
    assert prefs["memories"][0]["record"]["id"] == id3

    # 3. Consolidate merges the 2 similar domain facts into 1
    cons = client.post("/memories/alice/consolidate").json()
    assert cons["merged_clusters"] == 1
    assert cons["removed_count"] == 2
    assert len(cons["created_ids"]) == 1

    # 4. Seed a stale weak memory and prune it
    stale = MemoryRecord(
        id="stale-1",
        user_id="alice",
        task_id="old",
        category=MemoryCategory.DOMAIN_FACT,
        content="Very old note",
        importance=1.0,
        last_accessed_at=(datetime.now(timezone.utc) - timedelta(days=120)).isoformat(),
    )
    store.add_memories([stale])
    pruned = client.post("/memories/alice/prune").json()
    assert pruned["pruned_ids"] == ["stale-1"]
    assert pruned["pruned_count"] == 1

    # 5. Delete single memory (and 404 when already deleted / not owned)
    assert client.delete(f"/memories/alice/{id1}").status_code == 404  # Already consolidated away
    assert client.delete(f"/memories/bob/{id3}").status_code == 404    # Owned by alice, not bob
    del_one = client.delete(f"/memories/alice/{id3}")
    assert del_one.status_code == 200
    assert del_one.json()["deleted_count"] == 1

    # 6. Delete all remaining memories for alice (GDPR user data deletion)
    del_all = client.delete("/memories/alice")
    assert del_all.status_code == 200
    assert del_all.json()["deleted_count"] == 1
    assert client.get("/memories/alice").json()["total"] == 0
    assert client.get("/memories/bob").json()["total"] == 1
