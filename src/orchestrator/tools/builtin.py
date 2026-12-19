from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from orchestrator.config import settings
from orchestrator.state import SpecialistType
from orchestrator.tools.registry import ToolDefinition, ToolRegistry


# ---------------------------------------------------------------------------
# Input / Output Schemas for the Built-in Tools
# ---------------------------------------------------------------------------

class WebSearchInput(BaseModel):
    query: str = Field(min_length=1, description="Search query string")
    max_results: int = Field(default=5, ge=1, le=10)


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str


class WebSearchOutput(BaseModel):
    query: str
    results: list[SearchHit]


class FileReadInput(BaseModel):
    path: str = Field(description="Relative path inside the sandbox directory")


class FileReadOutput(BaseModel):
    path: str
    content: str


class FileWriteInput(BaseModel):
    path: str = Field(description="Relative path inside the sandbox directory")
    content: str


class FileWriteOutput(BaseModel):
    path: str
    bytes_written: int


class CodeExecutionInput(BaseModel):
    code: str = Field(min_length=1, description="Python code to execute in sandbox")
    timeout_seconds: int = Field(default=5, ge=1, le=10)


class CodeExecutionOutput(BaseModel):
    stdout: str
    stderr: str
    returncode: int


class DatabaseQueryInput(BaseModel):
    query: str = Field(min_length=1, description="Read-only SQL SELECT query")


class DatabaseQueryOutput(BaseModel):
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int


class ApiCallInput(BaseModel):
    url: str = Field(description="HTTP or HTTPS endpoint URL")
    method: Literal["GET", "POST"] = "GET"
    payload: dict[str, Any] | None = None


class ApiCallOutput(BaseModel):
    status_code: int
    body: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_sandbox_path(sandbox_dir: Path, relative_path: str) -> Path:
    """Resolve a path strictly inside sandbox_dir, blocking path traversal."""
    if not relative_path or Path(relative_path).is_absolute():
        raise ValueError(f"Path must be relative to sandbox: '{relative_path}'")
    base = sandbox_dir.resolve()
    target = (base / relative_path).resolve()
    if not target.is_relative_to(base):
        raise PermissionError(f"Path traversal blocked: '{relative_path}'")
    return target


def _default_web_search(query: str, max_results: int) -> list[dict[str, str]]:
    """Query DuckDuckGo Instant Answer API (no API key required)."""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        )
        resp.raise_for_status()
        data = resp.json()

    hits: list[dict[str, str]] = []
    if data.get("AbstractText"):
        hits.append({
            "title": data.get("Heading") or query,
            "url": data.get("AbstractURL") or "",
            "snippet": data["AbstractText"],
        })
    for topic in data.get("RelatedTopics", []):
        if isinstance(topic, dict) and topic.get("Text"):
            hits.append({
                "title": topic["Text"].split(" - ")[0][:80],
                "url": topic.get("FirstURL") or "",
                "snippet": topic["Text"],
            })
        if len(hits) >= max_results:
            break
    return hits[:max_results]


def seed_sample_database(db_path: Path) -> None:
    """Create a small sample SQLite DB inside the sandbox if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY,
                category TEXT NOT NULL,
                value REAL NOT NULL,
                recorded_at TEXT NOT NULL
            )
            """
        )
        existing = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
        if existing == 0:
            conn.executemany(
                "INSERT INTO metrics (category, value, recorded_at) VALUES (?, ?, ?)",
                [
                    ("latency_ms", 120.5, "2026-12-01"),
                    ("latency_ms", 98.2, "2026-12-02"),
                    ("accuracy", 0.91, "2026-12-01"),
                    ("accuracy", 0.94, "2026-12-02"),
                ],
            )
            conn.commit()


# ---------------------------------------------------------------------------
# Registry Factory
# ---------------------------------------------------------------------------

def build_default_registry(
    sandbox_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    search_fn: Callable[[str, int], list[dict[str, str]]] | None = None,
    http_client: httpx.Client | None = None,
) -> ToolRegistry:
    """Build a ToolRegistry populated with the five Phase-1 built-in tools."""
    base_dir = Path(sandbox_dir or settings.sandbox_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    sqlite_path = Path(db_path).resolve() if db_path else (base_dir / "orchestrator.db")
    if not sqlite_path.exists():
        seed_sample_database(sqlite_path)

    search_backend = search_fn or _default_web_search
    registry = ToolRegistry()

    # 1. Web Search (Research only)
    def handle_web_search(inp: WebSearchInput) -> dict[str, Any]:
        results = search_backend(inp.query, inp.max_results)
        return {"query": inp.query, "results": results}

    registry.register(
        ToolDefinition(
            name="web_search",
            description="Search the web for factual information and references.",
            input_schema=WebSearchInput,
            output_schema=WebSearchOutput,
            allowed_specialists={SpecialistType.RESEARCH},
            rate_limit_per_minute=20,
            handler=handle_web_search,
        )
    )

    # 2a. File Read (All specialists, restricted to sandbox_dir)
    def handle_file_read(inp: FileReadInput) -> dict[str, Any]:
        target = _resolve_sandbox_path(base_dir, inp.path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found in sandbox: '{inp.path}'")
        return {"path": inp.path, "content": target.read_text(encoding="utf-8")}

    registry.register(
        ToolDefinition(
            name="file_read",
            description="Read a UTF-8 text file inside the sandbox directory.",
            input_schema=FileReadInput,
            output_schema=FileReadOutput,
            allowed_specialists={
                SpecialistType.RESEARCH,
                SpecialistType.DATA_ANALYSIS,
                SpecialistType.WRITING,
                SpecialistType.CODE_EXECUTION,
            },
            rate_limit_per_minute=30,
            handler=handle_file_read,
        )
    )

    # 2b. File Write (Writing & Code Execution, restricted to sandbox_dir)
    def handle_file_write(inp: FileWriteInput) -> dict[str, Any]:
        target = _resolve_sandbox_path(base_dir, inp.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        byte_count = target.write_text(inp.content, encoding="utf-8")
        return {"path": inp.path, "bytes_written": byte_count}

    registry.register(
        ToolDefinition(
            name="file_write",
            description="Write UTF-8 text to a file inside the sandbox directory.",
            input_schema=FileWriteInput,
            output_schema=FileWriteOutput,
            allowed_specialists={SpecialistType.WRITING, SpecialistType.CODE_EXECUTION},
            rate_limit_per_minute=20,
            handler=handle_file_write,
        )
    )

    # 3. Code Execution (Sandboxed isolated Python subprocess)
    def handle_code_execution(inp: CodeExecutionInput) -> dict[str, Any]:
        safe_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        proc = subprocess.run(
            [sys.executable, "-I", "-c", inp.code],
            cwd=base_dir,
            timeout=inp.timeout_seconds,
            capture_output=True,
            text=True,
            env=safe_env,
        )
        return {
            "stdout": proc.stdout[:10_000],
            "stderr": proc.stderr[:10_000],
            "returncode": proc.returncode,
        }

    registry.register(
        ToolDefinition(
            name="code_execution",
            description="Execute Python code in an isolated, time-limited sandbox.",
            input_schema=CodeExecutionInput,
            output_schema=CodeExecutionOutput,
            allowed_specialists={SpecialistType.CODE_EXECUTION, SpecialistType.DATA_ANALYSIS},
            rate_limit_per_minute=10,
            handler=handle_code_execution,
        )
    )

    # 4. Database Query (Read-only SQLite SELECT queries)
    def handle_database_query(inp: DatabaseQueryInput) -> dict[str, Any]:
        cleaned = re.sub(r"/\*.*?\*/", "", inp.query, flags=re.DOTALL).strip()
        cleaned = re.sub(r"^(--[^\n]*\n\s*)+", "", cleaned).strip()
        if ";" in cleaned.rstrip(";"):
            raise ValueError("Multiple SQL statements are not allowed")
        sql = cleaned.rstrip(";").strip()
        if not re.match(r"^(SELECT|WITH|PRAGMA\s+(table_info|table_list)\b)", sql, re.IGNORECASE):
            raise PermissionError("Only read-only SELECT/WITH queries are permitted")

        conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(sql)
            fetched = cursor.fetchmany(200)
            columns = [desc[0] for desc in (cursor.description or [])]
            rows = [dict(row) for row in fetched]
            return {"columns": columns, "rows": rows, "row_count": len(rows)}
        finally:
            conn.close()

    registry.register(
        ToolDefinition(
            name="database_query",
            description="Run a read-only SQL SELECT query against the analytics SQLite database.",
            input_schema=DatabaseQueryInput,
            output_schema=DatabaseQueryOutput,
            allowed_specialists={SpecialistType.DATA_ANALYSIS},
            rate_limit_per_minute=30,
            handler=handle_database_query,
        )
    )

    # 5. API Call (HTTP GET/POST with URL validation)
    def handle_api_call(inp: ApiCallInput) -> dict[str, Any]:
        parsed = urlparse(inp.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid HTTP(S) URL: '{inp.url}'")

        if http_client is not None:
            resp = http_client.request(inp.method, inp.url, json=inp.payload)
        else:
            with httpx.Client(timeout=10.0) as client:
                resp = client.request(inp.method, inp.url, json=inp.payload)
        return {"status_code": resp.status_code, "body": resp.text[:10_000]}

    registry.register(
        ToolDefinition(
            name="api_call",
            description="Make an HTTP GET or POST request to an external JSON/text API.",
            input_schema=ApiCallInput,
            output_schema=ApiCallOutput,
            allowed_specialists={SpecialistType.RESEARCH, SpecialistType.DATA_ANALYSIS},
            rate_limit_per_minute=15,
            handler=handle_api_call,
        )
    )

    return registry
