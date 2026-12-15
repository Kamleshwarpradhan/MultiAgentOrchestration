from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field


class MemoryCategory(str, Enum):
    TASK_OUTCOME = "task_outcome"       # What the user asked + approach that worked/failed
    DOMAIN_FACT = "domain_fact"         # Facts discovered (e.g., table names, API endpoints)
    USER_PREFERENCE = "user_preference" # Formatting/style preferences observed for this user


class MemoryRecord(BaseModel):
    """Single long-term memory entry persisted in ChromaDB."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    user_id: str
    task_id: str
    category: MemoryCategory
    content: str = Field(description="Natural-language text embedded for semantic retrieval")
    plan_summary: str = ""
    tools_used: list[str] = Field(default_factory=list)
    worked: bool = True
    importance: float = Field(default=1.0, ge=0.0, le=5.0)
    access_count: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_accessed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ExtractedMemoryItem(BaseModel):
    category: MemoryCategory
    content: str = Field(description="Concise, reusable takeaway for future tasks")
    worked: bool = True


class ExtractedMemories(BaseModel):
    """Structured output returned by Gemini when distilling a completed task."""

    items: list[ExtractedMemoryItem]