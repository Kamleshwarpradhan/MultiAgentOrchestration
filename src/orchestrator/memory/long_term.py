from __future__ import annotations

import json
from typing import Any

import chromadb
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from orchestrator.config import settings
from orchestrator.llm import get_llm
from orchestrator.memory.schemas import ExtractedMemories, MemoryCategory, MemoryRecord
from orchestrator.state import OrchestratorState


class LongTermMemoryStore:
    """Persistent semantic memory store backed by ChromaDB and scoped per user_id."""

    def __init__(
        self,
        client: Any | None = None,
        collection_name: str = "agent_memories",
        embedding_function: Any | None = None,
    ) -> None:
        self._client = client or chromadb.PersistentClient(path=settings.chroma_persist_dir)
        kwargs: dict[str, Any] = {"name": collection_name}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self._collection = self._client.get_or_create_collection(**kwargs)

    @staticmethod
    def _to_metadata(record: MemoryRecord) -> dict[str, str | int | float | bool]:
        return {
            "user_id": record.user_id,
            "task_id": record.task_id,
            "category": record.category.value,
            "plan_summary": record.plan_summary,
            "tools_used": json.dumps(record.tools_used),
            "worked": record.worked,
            "importance": record.importance,
            "access_count": record.access_count,
            "created_at": record.created_at,
            "last_accessed_at": record.last_accessed_at,
        }

    @staticmethod
    def _from_row(mem_id: str, document: str, meta: dict[str, Any]) -> MemoryRecord:
        return MemoryRecord(
            id=mem_id,
            user_id=str(meta["user_id"]),
            task_id=str(meta["task_id"]),
            category=MemoryCategory(meta["category"]),
            content=document,
            plan_summary=str(meta.get("plan_summary", "")),
            tools_used=json.loads(str(meta.get("tools_used", "[]"))),
            worked=bool(meta.get("worked", True)),
            importance=float(meta.get("importance", 1.0)),
            access_count=int(meta.get("access_count", 0)),
            created_at=str(meta["created_at"]),
            last_accessed_at=str(meta["last_accessed_at"]),
        )

    def add_memories(self, records: list[MemoryRecord]) -> list[str]:
        """Embed and upsert MemoryRecords into ChromaDB, returning stored IDs."""
        if not records:
            return []
        self._collection.upsert(
            ids=[r.id for r in records],
            documents=[r.content for r in records],
            metadatas=[self._to_metadata(r) for r in records],
        )
        return [r.id for r in records]

    def query_memories(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        category: MemoryCategory | None = None,
    ) -> list[tuple[MemoryRecord, float]]:
        """Retrieve the top-k semantically similar memories for `user_id`.

        Returns a list of `(MemoryRecord, similarity_score)` tuples ordered by relevance.
        Note: ChromaDB returns `distances` (lower = closer), so `similarity = max(0.0, 1.0 - dist)`.
        """
        where_filter = None
        if category is None:
            where_filter = {"user_id":user_id}
        else:
            where_filter = {"$and":[{"user_id":user_id},{"category":category.value}]}

        existing_memories = self._collection.get(where=where_filter)
        if not existing_memories["ids"]:
            return []
        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, len(existing_memories["ids"])),
            where=where_filter,
        )
        return [
            (self._from_row(mid, doc, meta), max(0.0, 1.0 - dist))
            for mid, doc, meta, dist in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
            )
        ]

    def get_user_memories(self, user_id: str) -> list[MemoryRecord]:
        """Return every long-term MemoryRecord stored for `user_id` (used by Dashboard & Manager)."""
        res = self._collection.get(where={"user_id": user_id})
        return [self._from_row(mid, doc, meta) for mid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"])]

    def delete_user_memories(self, user_id: str, memory_id: str | None = None) -> int:
        """Delete all memories for `user_id`, or one specific `memory_id` belonging to `user_id`.

        Returns the number of deleted records.
        """
        if memory_id:
            existing = self._collection.get(ids=[memory_id], where={"user_id": user_id})["ids"]
            if existing:
                self._collection.delete(ids=existing)
            return len(existing)
        else:
            res = self._collection.get(where={"user_id": user_id})
            if res["ids"]:
                self._collection.delete(ids=res["ids"])
            return len(res["ids"])


def extract_memories_from_task(
    state: OrchestratorState,
    user_id: str = "default_user",
    llm: BaseChatModel | None = None,
) -> list[MemoryRecord]:
    """Use Gemini structured output after task completion to extract reusable memories.

    Extracts: what the user asked, what approach/tools worked or failed, domain facts discovered,
    and any observed user preferences, returning ready-to-store MemoryRecord objects.
    """
    plan = state.get("plan")
    completed = state.get("completed_subtasks", {})
    reviews = state.get("review_results", {})

    plan_data = plan.model_dump() if plan else None
    completed_data = {sid: res.model_dump() for sid, res in completed.items()}
    reviews_data = {sid: rev.model_dump() for sid, rev in reviews.items()}
    prompt = f"""
    You are given the following information from a completed task:

    User Request: {state['user_request']}
    Plan:
    {json.dumps(plan_data)}
    Completed Subtasks:
    {json.dumps(completed_data)}
    Review Results:
    {json.dumps(reviews_data)}
    Final Output:
    {json.dumps(state.get('final_output', {}), indent=2)}

    Please extract reusable memories from this task in the following format:

    [Summary of what the user asked]
    [Summary of what approach/tools worked or failed]
    [Domain facts discovered]
    [Observed user preferences]
    """
    llm = llm or get_llm("supervisor")
    extracted_memories = llm.with_structured_output(ExtractedMemories).invoke(
        [
            SystemMessage(content="You are a helpful assistant."),
            HumanMessage(content=prompt),
        ]
    )

    plan_summary = plan.goal_summary if plan else ""
    tools_used = sorted({
        tc["tool"]
        for res in completed.values()
        for tc in res.tool_calls
        if "tool" in tc
    })
    
    memories = []
    for item in extracted_memories.items:
        memory = MemoryRecord(
            user_id=user_id,
            task_id=state["task_id"],
            category=item.category,
            content=item.content,
            plan_summary=plan_summary,
            tools_used=tools_used,
            worked=item.worked,
        )
        memories.append(memory)
    return memories
    