from __future__ import annotations

from typing import TYPE_CHECKING

from orchestrator.config import settings

if TYPE_CHECKING:
    from langfuse.langchain import CallbackHandler


def is_langfuse_enabled() -> bool:
    """Return True when both Langfuse public and secret keys are configured."""
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


def get_langfuse_callback() -> "CallbackHandler | None":
    """Return a Langfuse LangChain CallbackHandler if configured, else None."""
    if not is_langfuse_enabled():
        return None

    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    base_url = settings.langfuse_host or settings.langfuse_base_url
    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=base_url,
    )
    return CallbackHandler(public_key=settings.langfuse_public_key)


def flush_langfuse() -> None:
    """Flush buffered Langfuse spans safely before a short-lived script or background run ends."""
    if not is_langfuse_enabled():
        return

    from langfuse import get_client

    try:
        get_client(public_key=settings.langfuse_public_key).flush()
    except Exception:
        # Observability should never crash or fail a completed task run.
        pass
