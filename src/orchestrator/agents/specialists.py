from __future__ import annotations

from orchestrator.memory.working import WorkingMemoryStore
import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from orchestrator.llm import get_llm
from orchestrator.state import (
    OrchestratorState,
    SpecialistType,
    Subtask,
    SubtaskResult,
)
from orchestrator.tools.registry import ToolRegistry

SPECIALIST_PROMPTS: dict[SpecialistType, str] = {
    SpecialistType.RESEARCH: (
        "You are the Research Specialist. Use web_search, api_call, and file_read "
        "to gather accurate facts and cite sources."
    ),
    SpecialistType.DATA_ANALYSIS: (
        "You are the Data Analysis Specialist. Use database_query, code_execution, "
        "api_call, and file_read to compute verified metrics and insights."
    ),
    SpecialistType.WRITING: (
        "You are the Writing Specialist. Use file_read and file_write to draft clear, "
        "well-structured deliverables matching the requested format."
    ),
    SpecialistType.CODE_EXECUTION: (
        "You are the Code Execution Specialist. Use code_execution, file_read, and "
        "file_write to write, test, and verify Python code in the sandbox."
    ),
}


class SpecialistOutput(BaseModel):
    """Structured final output extracted after a specialist finishes tool calls."""

    summary: str = Field(description="Concise summary of the completed subtask result")
    details: str = Field(description="Full findings, data, or artifact text")
    confidence: float = Field(ge=0.0, le=1.0, description="Self-assessed confidence (0-1)")


def _build_specialist_messages(
    subtask: Subtask,
    state: OrchestratorState,
) -> list[BaseMessage]:
    """Assemble system & human messages with dependency outputs and retry feedback."""
    completed = state.get("completed_subtasks", {})
    reviews = state.get("review_results", {})

    # 1. Gather outputs from finished dependency subtasks (e.g., t2 reads t1's output)
    dep_sections: list[str] = []
    for dep_id in subtask.dependencies:
        dep_res = completed.get(dep_id)
        if dep_res is not None:
            dep_sections.append(f"- {dep_id}: {json.dumps(dep_res.output)}")
    dep_text = "\n".join(dep_sections) if dep_sections else "None"

    # 2. Check if this is a retry (either specialist failed earlier OR reviewer rejected it)
    retry_notes: list[str] = []
    prev_result = completed.get(subtask.id)
    if prev_result and prev_result.status == "Failed" and prev_result.error:
        retry_notes.append(
            f"Previous attempt FAILED with error: {prev_result.error}. "
            "Try a different approach."
        )

    prev_review = reviews.get(subtask.id)
    if prev_review and not prev_review.approved:
        issues_str = "; ".join(prev_review.issues) or "None listed"
        retry_notes.append(
            f"Reviewer REJECTED previous output. Feedback: {prev_review.feedback}. "
            f"Issues to fix: {issues_str}"
        )

    retry_block = "\n\nRetry instructions:\n" + "\n".join(retry_notes) if retry_notes else ""

    human_prompt = (
        f"Overall user request: {state['user_request']}\n\n"
        f"Your subtask ({subtask.id}): {subtask.description}\n"
        f"Required inputs: {subtask.required_input}\n"
        f"Expected output format: {subtask.expected_output_format}\n\n"
        f"Outputs from dependency subtasks:\n{dep_text}"
        f"{retry_block}"
    )

    return [
        SystemMessage(content=SPECIALIST_PROMPTS[subtask.assigned_specialist]),
        HumanMessage(content=human_prompt),
    ]

def run_specialist_subtask(
    subtask: Subtask,
    state: OrchestratorState,
    registry: ToolRegistry,
    llm: BaseChatModel | None = None,
    max_steps: int = 5,
) -> SubtaskResult:
    """Execute one Subtask with permitted tools and return a SubtaskResult."""
    model = llm or get_llm("specialist")
    attempt = state.get("retry_count", {}).get(subtask.id, 0) + 1
    tool_calls_log: list[dict[str, Any]] = []

    try:
        # Get permitted LangChain tools for subtask.assigned_specialist and build a {tool.name: tool} lookup dict.
        tools = registry.to_langchain_tools(subtask.assigned_specialist)
        tools_by_name = {tool.name: tool for tool in tools}

        # Bind tools to `model` (if tools exist) and build initial `messages`
        # via `_build_specialist_messages(subtask, state)`.
        llm_with_tools = model.bind_tools(tools) if tools else model
        messages = _build_specialist_messages(subtask, state)

        # Loop up to `max_steps`:
        #   - ai_msg = llm_with_tools.invoke(messages); messages.append(ai_msg)
        #   - If `not ai_msg.tool_calls`: break! (LLM is done calling tools)
        #   - Otherwise, for each call in `ai_msg.tool_calls`:
        #       * Run tool = tools_by_name[call["name"]].invoke(call["args"])
        #       * Record {"tool": call["name"], "args": call["args"]} in `tool_calls_log`
        #       * Append ToolMessage(content=str(result), tool_call_id=call["id"]) to `messages`
        for _ in range(max_steps):
            ai_msg = llm_with_tools.invoke(messages)
            messages.append(ai_msg)

            if not getattr(ai_msg, "tool_calls", None):
                break

            for call in ai_msg.tool_calls:
                tool_name = call["name"]
                tool_args = call.get("args", {})
                if tool_name not in tools_by_name:
                    tool_result: Any = (
                        f"Tool '{tool_name}' is not available to "
                        f"{subtask.assigned_specialist.value}."
                    )
                else:
                    tool_result = tools_by_name[tool_name].invoke(tool_args)

                tool_calls_log.append(
                    {"tool": tool_name, "args": tool_args, "output": tool_result}
                )
                messages.append(
                    ToolMessage(
                        content=json.dumps(tool_result, default=str),
                        tool_call_id=call["id"],
                    )
                )
        else:
            raise RuntimeError(
                f"Specialist '{subtask.assigned_specialist.value}' exceeded max_steps ({max_steps})"
            )

        #Extract structured final output:
        structured: SpecialistOutput = model.with_structured_output(SpecialistOutput).invoke(
            messages + [HumanMessage(content="Provide your final structured answer and confidence.")]
        )

        # Return SubtaskResult
        return SubtaskResult(
            subtask_id=subtask.id,
            status="Success",
            output={"summary": structured.summary, "details": structured.details},
            confidence=structured.confidence,
            error=None,
            attempts=attempt,
            tool_calls=tool_calls_log,
        )
    except Exception as exc:
        # Return failed SubtaskResult
        return SubtaskResult(
            subtask_id=subtask.id,
            status="Failed",
            output={},
            confidence=0.0,
            error=str(exc),
            attempts=attempt,
            tool_calls=tool_calls_log,
        )


def make_specialist_node(
    registry: ToolRegistry,
    llm: BaseChatModel | None = None,
    working_memory: WorkingMemoryStore | None = None,
):
    """Return a LangGraph node that runs a single dispatched subtask."""
    def specialist_node(state: dict[str, Any]) -> dict[str, Any]:

        subtask: Subtask = state["subtask"]
        result = run_specialist_subtask(subtask, state, registry, llm=llm)

        if working_memory is not None and state.get("task_id"):
            working_memory.save_subtask_result(state["task_id"], result)
            if result.status == "Failed" and result.error:
                working_memory.append_error(
                    state["task_id"],
                    f"specialist:{subtask.id}",
                    result.error,
                )

        return {
            "completed_subtasks": {subtask.id: result},
            "retry_count": {subtask.id: result.attempts},
            "execution_trace": [
                {
                    "node": f"specialist:{subtask.assigned_specialist.value}",
                    "subtask_id": subtask.id,
                    "status": result.status,
                    "confidence": result.confidence,
                    "attempts": result.attempts,
                }
            ],
        }

    return specialist_node