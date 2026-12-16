from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from orchestrator.config import settings
from orchestrator.llm import get_llm
from orchestrator.memory.long_term import LongTermMemoryStore
from orchestrator.memory.schemas import MemoryCategory, MemoryRecord


class ConsolidatedMemory(BaseModel):
    """Structured output returned by Gemini when merging redundant memories."""

    summary: str = Field(description="Single concise memory combining all input memories")
    worked: bool = True


class MemoryManager:
    """Manages importance reinforcement, exponential time decay, and consolidation."""

    def __init__(
        self,
        store: LongTermMemoryStore,
        half_life_days: float | None = None,
        min_importance: float | None = None,
        consolidation_threshold: float | None = None,
    ) -> None:
        self._store = store
        self._half_life_days = half_life_days or settings.memory_half_life_days
        self._min_importance = min_importance or settings.memory_min_importance
        self._consolidation_threshold = (
            consolidation_threshold or settings.memory_consolidation_threshold
        )

    def compute_effective_score(
        self,
        record: MemoryRecord,
        now: datetime | None = None,
    ) -> float:
        """Compute time-decayed importance: `importance * 0.5**(days_since_access / half_life)`."""
        current = now or datetime.now(timezone.utc)
        last_dt = datetime.fromisoformat(record.last_accessed_at)
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        days_elapsed = max(0.0, (current - last_dt).total_seconds() / 86400.0)
        decay_factor = 0.5 ** (days_elapsed / self._half_life_days)
        return round(record.importance * decay_factor, 4)

    def record_access(
        self,
        user_id: str,
        memory_ids: list[str],
        now: datetime | None = None,
    ) -> list[MemoryRecord]:
        """Reinforce accessed memories by bumping access_count, importance, and timestamp."""
        if not memory_ids:
            return []

        id_set = set(memory_ids)
        timestamp = (now or datetime.now(timezone.utc)).isoformat()
        updated: list[MemoryRecord] = []

        for record in self._store.get_user_memories(user_id):
            if record.id not in id_set:
                continue
            updated.append(
                record.model_copy(
                    update={
                        "access_count": record.access_count + 1,
                        "importance": min(5.0, record.importance + 0.25),
                        "last_accessed_at": timestamp,
                    }
                )
            )

        if updated:
            self._store.add_memories(updated)
        return updated


    def retrieve_ranked(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        record_hit: bool = True,
    ) -> list[tuple[MemoryRecord, float]]:
        """Query ChromaDB and re-rank hits by `similarity * effective_score`.

        If `record_hit=True`, also reinforces the returned memories via `record_access`.
        """
        candidates = self._store.query_memories(user_id, query, top_k=top_k * 2)
        candidates = [(rec, round(sim * self.compute_effective_score(rec), 4)) for rec,sim in candidates]
        ranked = sorted(candidates, key=lambda x:x[1], reverse=True)[:top_k]
        if record_hit and ranked:
            self.record_access(user_id, [rec.id for rec, _ in ranked])
        return ranked

    def decay_and_prune(
        self,
        user_id: str,
        now: datetime | None = None,
    ) -> list[str]:
        """Delete stale memories whose decayed `effective_score` falls below `min_importance`.

        Returns the list of pruned memory IDs.
        """
        pruned_ids: list[str] = []
        for mem in self._store.get_user_memories(user_id):
            if self.compute_effective_score(mem, now=now) < self._min_importance:
                self._store.delete_user_memories(user_id, memory_id=mem.id)
                pruned_ids.append(mem.id)
        return pruned_ids

    def consolidate_user_memories(
        self,
        user_id: str,
        llm: BaseChatModel | None = None,
    ) -> dict[str, Any]:
        """Merge clusters of near-duplicate memories (per category) into concise summaries.

        Returns `{"merged_clusters": int, "removed_count": int, "created_ids": list[str]}`.
        """
        records = self._store.get_user_memories(user_id)
        visited: set[str] = set()
        merged_clusters = 0
        removed_count = 0
        created_ids: list[str] = []
        model: BaseChatModel | None = llm

        for rec in records:
            if rec.id in visited:
                continue

            peers = self._store.query_memories(
                user_id,
                rec.content,
                top_k=5,
                category=rec.category,
            )
            cluster = [
                p for p, sim in peers
                if p.id not in visited and sim >= self._consolidation_threshold
            ]
            if len(cluster) < 2:
                continue

            visited.update(c.id for c in cluster)
            if model is None:
                model = get_llm("supervisor")

            bullets = "\n".join(f"- {c.content}" for c in cluster)
            consolidated: ConsolidatedMemory = model.with_structured_output(
                ConsolidatedMemory
            ).invoke([
                SystemMessage(
                    content=(
                        "Merge these similar agent memories into one concise, "
                        "non-redundant summary preserving key facts."
                    )
                ),
                HumanMessage(content=f"Memories ({rec.category.value}):\n{bullets}"),
            ])

            new_record = MemoryRecord(
                user_id=user_id,
                task_id=cluster[0].task_id,
                category=rec.category,
                content=consolidated.summary,
                plan_summary=cluster[0].plan_summary,
                tools_used=sorted({t for c in cluster for t in c.tools_used}),
                worked=consolidated.worked,
                importance=min(5.0, max(c.importance for c in cluster) + 0.25),
                access_count=sum(c.access_count for c in cluster),
            )
            self._store.add_memories([new_record])
            for c in cluster:
                self._store.delete_user_memories(user_id, memory_id=c.id)

            merged_clusters += 1
            removed_count += len(cluster)
            created_ids.append(new_record.id)

        return {
            "merged_clusters": merged_clusters,
            "removed_count": removed_count,
            "created_ids": created_ids,
        }