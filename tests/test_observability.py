from __future__ import annotations

import pytest

from orchestrator import observability
from orchestrator.config import settings


def test_get_langfuse_callback_returns_none_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    monkeypatch.setattr(settings, "langfuse_secret_key", "")

    assert observability.is_langfuse_enabled() is False
    assert observability.get_langfuse_callback() is None


def test_get_langfuse_callback_returns_handler_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-lf-test-unit")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-test-unit")
    monkeypatch.setattr(settings, "langfuse_base_url", "https://cloud.langfuse.com")

    assert observability.is_langfuse_enabled() is True
    handler = observability.get_langfuse_callback()
    assert handler is not None
