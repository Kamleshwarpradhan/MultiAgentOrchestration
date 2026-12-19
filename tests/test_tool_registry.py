from __future__ import annotations

import os
import subprocess
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from orchestrator.state import SpecialistType
from orchestrator.tools import ToolDefinition, ToolRegistry, build_default_registry


class EchoIn(BaseModel):
    text: str


class EchoOut(BaseModel):
    echoed: str


def test_rbac_blocks_unauthorized_specialist_and_logs_failure(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)

    with pytest.raises(PermissionError):
        registry.invoke("code_execution", SpecialistType.WRITING, {"code": "print(1)"})

    logs = registry.get_logs(tool_name="code_execution")
    assert len(logs) == 1
    assert logs[0].success is False
    assert logs[0].agent_name == "writing"
    assert "not allowed" in (logs[0].error or "")


def test_rate_limit_blocks_excess_calls() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="echo",
            description="Echo text",
            input_schema=EchoIn,
            output_schema=EchoOut,
            allowed_specialists={SpecialistType.WRITING},
            rate_limit_per_minute=2,
            handler=lambda inp: {"echoed": inp.text},
        )
    )

    assert registry.invoke("echo", SpecialistType.WRITING, {"text": "1"}) == {"echoed": "1"}
    assert registry.invoke("echo", SpecialistType.WRITING, {"text": "2"}) == {"echoed": "2"}

    with pytest.raises(RuntimeError, match="Rate limit exceeded"):
        registry.invoke("echo", SpecialistType.WRITING, {"text": "3"})

    logs = registry.get_logs(tool_name="echo")
    assert [entry.success for entry in logs] == [True, True, False]


def test_input_validation_failure_is_logged(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)

    with pytest.raises(ValidationError):
        registry.invoke("file_read", SpecialistType.RESEARCH, {})

    logs = registry.get_logs(tool_name="file_read")
    assert len(logs) == 1
    assert logs[0].success is False


def test_file_read_write_and_path_traversal_blocked(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)

    write_res = registry.invoke(
        "file_write",
        SpecialistType.WRITING,
        {"path": "notes/summary.txt", "content": "hello world"},
    )
    assert write_res == {"path": "notes/summary.txt", "bytes_written": 11}

    read_res = registry.invoke(
        "file_read",
        SpecialistType.RESEARCH,
        {"path": "notes/summary.txt"},
    )
    assert read_res == {"path": "notes/summary.txt", "content": "hello world"}

    with pytest.raises(PermissionError, match="Path traversal blocked"):
        registry.invoke("file_read", SpecialistType.RESEARCH, {"path": "../secret.txt"})

    with pytest.raises(ValueError, match="relative"):
        registry.invoke("file_read", SpecialistType.RESEARCH, {"path": "/etc/passwd"})


def test_code_execution_sandbox_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOP_SECRET_API_KEY", "should-not-leak")
    registry = build_default_registry(sandbox_dir=tmp_path)

    res = registry.invoke(
        "code_execution",
        SpecialistType.CODE_EXECUTION,
        {"code": "import os; print(2 + 2); print(os.environ.get('TOP_SECRET_API_KEY', 'clean'))"},
    )
    assert res["returncode"] == 0
    assert res["stdout"].strip().splitlines() == ["4", "clean"]

    with pytest.raises(subprocess.TimeoutExpired):
        registry.invoke(
            "code_execution",
            SpecialistType.CODE_EXECUTION,
            {"code": "import time; time.sleep(3)", "timeout_seconds": 1},
        )


def test_database_query_select_only(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)

    res = registry.invoke(
        "database_query",
        SpecialistType.DATA_ANALYSIS,
        {"query": "SELECT category, value FROM metrics ORDER BY id LIMIT 2"},
    )
    assert res["columns"] == ["category", "value"]
    assert res["row_count"] == 2

    with pytest.raises(PermissionError, match="SELECT"):
        registry.invoke(
            "database_query",
            SpecialistType.DATA_ANALYSIS,
            {"query": "DELETE FROM metrics"},
        )

    with pytest.raises(ValueError, match="Multiple SQL statements"):
        registry.invoke(
            "database_query",
            SpecialistType.DATA_ANALYSIS,
            {"query": "SELECT 1; DROP TABLE metrics"},
        )


def test_web_search_and_api_call(tmp_path: Path) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"ok": True, "url": str(request.url)})
    )
    client = httpx.Client(transport=transport)
    registry = build_default_registry(
        sandbox_dir=tmp_path,
        search_fn=lambda q, n: [{"title": f"Result for {q}", "url": "https://example.com", "snippet": "..."}],
        http_client=client,
    )

    search_res = registry.invoke(
        "web_search",
        SpecialistType.RESEARCH,
        {"query": "langgraph", "max_results": 3},
    )
    assert len(search_res["results"]) == 1
    assert search_res["results"][0]["title"] == "Result for langgraph"

    api_res = registry.invoke(
        "api_call",
        SpecialistType.RESEARCH,
        {"url": "https://api.example.com/data", "method": "GET"},
    )
    assert api_res["status_code"] == 200
    assert '"ok":true' in api_res["body"]

    with pytest.raises(ValueError, match="Invalid HTTP"):
        registry.invoke(
            "api_call",
            SpecialistType.RESEARCH,
            {"url": "file:///etc/passwd", "method": "GET"},
        )


def test_to_langchain_tools_bridges_and_logs(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)
    writing_tools = registry.to_langchain_tools(SpecialistType.WRITING)
    names = {tool.name for tool in writing_tools}

    assert names == {"file_read", "file_write"}

    file_write_tool = next(t for t in writing_tools if t.name == "file_write")
    out = file_write_tool.invoke({"path": "draft.md", "content": "# Plan"})
    assert out == {"path": "draft.md", "bytes_written": 6}

    logs = registry.get_logs(tool_name="file_write", specialist=SpecialistType.WRITING)
    assert len(logs) == 1
    assert logs[0].success is True
    assert logs[0].latency_ms >= 0


def test_database_pragma_and_langchain_tool_error_recovery(tmp_path: Path) -> None:
    registry = build_default_registry(sandbox_dir=tmp_path)

    # Read-only schema inspection works cleanly
    pragma_res = registry.invoke(
        "database_query",
        SpecialistType.DATA_ANALYSIS,
        {"query": "PRAGMA table_info(metrics)"},
    )
    assert pragma_res["row_count"] >= 4
    assert any(row["name"] == "category" for row in pragma_res["rows"])

    # LangChain StructuredTool wrapper catches errors into a string instead of crashing
    db_tool = next(
        t for t in registry.to_langchain_tools(SpecialistType.DATA_ANALYSIS) if t.name == "database_query"
    )
    err_msg = db_tool.invoke({"query": "DELETE FROM metrics"})
    assert isinstance(err_msg, str)
    assert "Tool error:" in err_msg
    assert registry.get_logs(tool_name="database_query")[-1].success is False
