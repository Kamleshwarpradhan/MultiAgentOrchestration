from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, ConfigDict, Field

from orchestrator.state import SpecialistType


class ToolInvocationLog(BaseModel):
    """Structured observability record emitted for every tool invocation."""

    tool_name: str
    agent_name: str
    inputs: dict[str, Any]
    outputs: dict[str, Any] | None = None
    latency_ms: float
    success: bool
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ToolDefinition(BaseModel):
    """Metadata, schemas, access control, and handler for a registered tool."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    allowed_specialists: set[SpecialistType]
    rate_limit_per_minute: int = Field(default=10, ge=1)
    handler: Callable[[Any], dict[str, Any]]


class ToolRegistry:
    """Central registry enforcing RBAC, rate limits, schema validation, and logging."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._call_times: dict[str, deque[float]] = defaultdict(deque)
        self._logs: list[ToolInvocationLog] = []
        self._lock = threading.Lock()

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool definition; fails fast on duplicate names."""
        with self._lock:
            if tool.name in self._tools:
                raise ValueError(f"Tool '{tool.name}' is already registered")
            self._tools[tool.name] = tool

    def get(self, tool_name: str) -> ToolDefinition:
        """Return the tool definition or raise KeyError if missing."""
        if tool_name not in self._tools:
            raise KeyError(f"Unknown tool: '{tool_name}'")
        return self._tools[tool_name]

    def get_tools_for_specialist(self, specialist: SpecialistType) -> list[ToolDefinition]:
        """Return all tools that the given specialist is permitted to invoke."""
        return [
            tool for tool in self._tools.values()
            if specialist in tool.allowed_specialists
        ]

    def invoke(
        self,
        tool_name: str,
        specialist: SpecialistType,
        raw_inputs: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate permissions, rate limits, and schemas, then execute and log."""
        start = time.perf_counter()
        try:
            tool = self.get(tool_name)

            if specialist not in tool.allowed_specialists:
                raise PermissionError(
                    f"Specialist '{specialist.value}' is not allowed to use tool '{tool_name}'"
                )

            self._check_and_record_rate_limit(tool_name, tool.rate_limit_per_minute)

            validated_input = tool.input_schema.model_validate(raw_inputs)
            raw_output = tool.handler(validated_input)
            validated_output = tool.output_schema.model_validate(raw_output).model_dump()

            self._append_log(
                ToolInvocationLog(
                    tool_name=tool_name,
                    agent_name=specialist.value,
                    inputs=raw_inputs,
                    outputs=validated_output,
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    success=True,
                )
            )
            return validated_output

        except Exception as exc:
            self._append_log(
                ToolInvocationLog(
                    tool_name=tool_name,
                    agent_name=specialist.value,
                    inputs=raw_inputs,
                    outputs=None,
                    latency_ms=(time.perf_counter() - start) * 1000.0,
                    success=False,
                    error=str(exc),
                )
            )
            raise

    def _check_and_record_rate_limit(self, tool_name: str, limit_per_minute: int) -> None:
        """Enforce a 60-second sliding-window rate limit per tool."""
        now = time.monotonic()
        with self._lock:
            window = self._call_times[tool_name]
            while window and (now - window[0]) > 60.0:
                window.popleft()
            if len(window) >= limit_per_minute:
                raise RuntimeError(
                    f"Rate limit exceeded for tool '{tool_name}' ({limit_per_minute}/min)"
                )
            window.append(now)

    def _append_log(self, log: ToolInvocationLog) -> None:
        with self._lock:
            self._logs.append(log)

    def get_logs(
        self,
        tool_name: str | None = None,
        specialist: SpecialistType | None = None,
    ) -> list[ToolInvocationLog]:
        """Return a snapshot of invocation logs, optionally filtered."""
        with self._lock:
            logs = list(self._logs)
        if tool_name is not None:
            logs = [entry for entry in logs if entry.tool_name == tool_name]
        if specialist is not None:
            logs = [entry for entry in logs if entry.agent_name == specialist.value]
        return logs

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    def to_langchain_tools(self, specialist: SpecialistType) -> list[StructuredTool]:
        """Adapt permitted tools into LangChain StructuredTools backed by this registry."""
        lc_tools: list[StructuredTool] = []
        for tool in self.get_tools_for_specialist(specialist):
            def _runner(_tool_name: str = tool.name, **kwargs: Any) -> dict[str, Any]:
                try:
                    return self.invoke(_tool_name, specialist, kwargs)
                except Exception as exc:
                    # Convert into ToolException so StructuredTool(handle_tool_error=...)
                    # returns the error message to the LLM instead of crashing the loop.
                    raise ToolException(str(exc)) from exc

            lc_tools.append(
                StructuredTool.from_function(
                    func=_runner,
                    name=tool.name,
                    description=tool.description,
                    args_schema=tool.input_schema,
                    handle_tool_error=lambda exc: f"Tool error: {exc}",
                )
            )
        return lc_tools
