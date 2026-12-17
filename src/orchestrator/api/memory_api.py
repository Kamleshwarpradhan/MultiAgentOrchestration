from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from orchestrator.api.review_api import create_review_router
from orchestrator.hitl import ApprovalQueueStore
from orchestrator.memory import (
    LongTermMemoryStore,
    MemoryCategory,
    MemoryManager,
    MemoryRecord,
    WorkingMemoryStore,
)


class MemoryView(BaseModel):
    """MemoryRecord enriched with its live time-decayed effective_score for the UI."""

    record: MemoryRecord
    effective_score: float
    similarity: float | None = None


class MemoryListResponse(BaseModel):
    user_id: str
    total: int
    counts_by_category: dict[str, int]
    memories: list[MemoryView]


class CreateMemoryRequest(BaseModel):
    category: MemoryCategory = MemoryCategory.DOMAIN_FACT
    content: str = Field(min_length=1)
    worked: bool = True
    tools_used: list[str] = Field(default_factory=list)
    importance: float = Field(default=1.0, ge=0.0, le=5.0)


class DeleteResponse(BaseModel):
    user_id: str
    deleted_count: int


def create_app(
    store: LongTermMemoryStore | None = None,
    manager: MemoryManager | None = None,
    llm: BaseChatModel | None = None,
    approval_queue: ApprovalQueueStore | None = None,
    working_memory: WorkingMemoryStore | None = None,
    compiled_graph: Any | None = None,
    supervisor_llm: BaseChatModel | None = None,
    specialist_llm: BaseChatModel | None = None,
    reviewer_llm: BaseChatModel | None = None,
    chat_llm: BaseChatModel | None = None,
) -> FastAPI:
    """Build the FastAPI app exposing memory inspection, management, and deletion."""
    app = FastAPI(title="Multi-Agent Memory API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state_deps: dict[str, Any] = {"store": store, "manager": manager}

    def _get_manager() -> tuple[LongTermMemoryStore, MemoryManager]:
        if state_deps["store"] is None:
            state_deps["store"] = LongTermMemoryStore()
        if state_deps["manager"] is None:
            state_deps["manager"] = MemoryManager(state_deps["store"])
        return state_deps["store"], state_deps["manager"]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/memories/{user_id}", response_model=MemoryListResponse)
    def list_user_memories(
        user_id: str,
        q: str | None = Query(default=None, description="Optional semantic search query"),
        category: MemoryCategory | None = Query(default=None),
    ) -> MemoryListResponse:
        """List or semantically search everything the system remembers about `user_id`."""
        mem_store, mem_mgr = _get_manager()

        if q:
            hits = mem_store.query_memories(user_id=user_id, query=q, top_k=20, category=category)
            views = [
                MemoryView(
                    record=rec,
                    effective_score=mem_mgr.compute_effective_score(rec),
                    similarity=round(sim, 4),
                )
                for rec, sim in hits
            ]
        else:
            records = mem_store.get_user_memories(user_id)
            if category is not None:
                records = [r for r in records if r.category == category]
            views = [
                MemoryView(
                    record=rec,
                    effective_score=mem_mgr.compute_effective_score(rec),
                )
                for rec in records
            ]
            views.sort(key=lambda v: v.effective_score, reverse=True)

        counts: dict[str, int] = {cat.value: 0 for cat in MemoryCategory}
        for view in views:
            counts[view.record.category.value] += 1

        return MemoryListResponse(
            user_id=user_id,
            total=len(views),
            counts_by_category=counts,
            memories=views,
        )
    
    @app.post("/memories/{user_id}", response_model=MemoryView, status_code=201)
    def create_memory(user_id: str, body: CreateMemoryRequest) -> MemoryView:
        """Manually store a memory for `user_id` (useful for user preferences or testing)."""
        mem_store,mem_manager = _get_manager()
        memory_record = MemoryRecord(
            user_id=user_id,
            task_id="manual",
            category=body.category,
            content=body.content,
            tools_used=body.tools_used,
            worked=body.worked,
            importance=body.importance,
        )
        mem_store.add_memories([memory_record])
        return MemoryView(
            record=memory_record,
            effective_score=mem_manager.compute_effective_score(memory_record),
        )

    @app.post("/memories/{user_id}/consolidate")
    def consolidate_memories(user_id: str) -> dict[str, Any]:
        """Trigger LLM consolidation to merge near-duplicate memories for `user_id`."""
        _, mem_manager = _get_manager()
        return mem_manager.consolidate_user_memories(user_id, llm=llm)

    @app.post("/memories/{user_id}/prune")
    def prune_stale_memories(user_id: str) -> dict[str, Any]:
        """Decay and remove stale memories below min_importance for `user_id`."""
        _,mem_manager = _get_manager()
        pruned = mem_manager.decay_and_prune(user_id)
        return {"user_id": user_id, "pruned_ids": pruned, "pruned_count": len(pruned)}

    @app.delete("/memories/{user_id}", response_model=DeleteResponse)
    def delete_all_user_memories(user_id: str) -> DeleteResponse:
        """Delete ALL long-term memories for `user_id` (user data deletion / GDPR request)."""
        mem_store,_ = _get_manager()
        deleted = mem_store.delete_user_memories(user_id)

        return DeleteResponse(user_id=user_id,deleted_count=deleted)

    @app.delete("/memories/{user_id}/{memory_id}", response_model=DeleteResponse)
    def delete_single_memory(user_id: str, memory_id: str) -> DeleteResponse:
        """Delete a single memory owned by `user_id`, returning 404 if not found."""
        mem_store,_ = _get_manager()
        deleted = mem_store.delete_user_memories(user_id,memory_id=memory_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Memory not found")

        return DeleteResponse(user_id=user_id,deleted_count=deleted)

    app.include_router(
        create_review_router(
            approval_queue=approval_queue,
            long_term_memory=store,
            working_memory=working_memory,
            compiled_graph=compiled_graph,
            supervisor_llm=supervisor_llm or llm,
            specialist_llm=specialist_llm,
            reviewer_llm=reviewer_llm,
            chat_llm=chat_llm or llm,
            store_getter=lambda: _get_manager()[0],
        )
    )

    return app


app = create_app()