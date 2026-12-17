from __future__ import annotations
from orchestrator.agents.supervisor import SYNTHESIS_SYSTEM_PROMPT
from orchestrator.memory.working import WorkingMemoryStore
from orchestrator.memory.long_term import LongTermMemoryStore, extract_memories_from_task
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from orchestrator.llm import get_llm
from orchestrator.state import ExecutionPlan, OrchestratorState, SpecialistType

PLANNING_SYSTEM_PROMPT = f"""You are the Supervisor Agent of a multi-agent orchestration system.
Your job is to decompose the user's request into a clear, minimal, dependency-ordered ExecutionPlan.

Available specialists (use ONLY these exact values for assigned_specialist):
- {SpecialistType.RESEARCH.value}: web search and API research to gather facts or external data.
- {SpecialistType.DATA_ANALYSIS.value}: SQLite database queries and Python data analysis.
- {SpecialistType.WRITING.value}: synthesizing findings, writing reports, or saving files.
- {SpecialistType.CODE_EXECUTION.value}: writing and running Python code in the sandbox.

Rules:
1. Give each subtask a unique short ID like "t1", "t2", "t3".
2. Only add a subtask ID to `dependencies` if that subtask genuinely needs its output.
   Independent subtasks should have empty `dependencies` so they can run in parallel.
3. Never create dependency cycles.
4. Keep subtasks concrete and specify expected output formats clearly.
5. Set `plan_confidence` (0.0-1.0) honestly and summarize your `reasoning`."""

SYNTHESIS_SYSTEM_PROMPT = """You are the Supervisor Agent synthesizing specialist outputs into a final answer.
Combine the verified subtask results into one clear, accurate, well-structured response that directly
answers the user's original request. If a human operator provided a decision or guidance, follow it."""


def intake_node(state: OrchestratorState,working_memory: WorkingMemoryStore | None = None) -> dict[str, Any]:
    """Initialize task tracking fields and record task intake in the execution trace."""
    user_request = state["user_request"].strip()
    user_id = state.get("user_id") or "default_user"

    if not user_request:
        raise ValueError("user_request cannot be empty")

    task_id = state.get("task_id") or uuid4().hex[:8]
    
    if working_memory is not None:
        working_memory.init_task(task_id,user_id,user_request)
    return {
        "task_id": task_id,
        "user_id": user_id,
        "retrieved_memories": [],
        "user_request": user_request,
        "plan": None,
        "completed_subtasks": {},
        "review_results": {},
        "retry_count": {},
        "needs_human_escalation": False,
        "require_human_review": bool(state.get("require_human_review", False)),
        "escalation_reason": None,
        "human_decision": None,
        "final_output": None,
        "execution_trace": [
            {
                "node": "intake",
                "task_id": task_id,
                "status": "received",
            }
        ],
    }

def _format_memories_for_prompt(memories: list[tuple[Any, float]]) -> str:
    """Group retrieved MemoryRecords into outcomes, preferences, and domain facts."""
    if not memories:
        return "No relevant past memories found."

    lines: list[str] = []
    for record, score in memories:
        status_tag = "WORKED" if record.worked else "FAILED"
        tools_str = ", ".join(record.tools_used) if record.tools_used else "none"
        lines.append(
            f"- [{record.category.value} | {status_tag} | sim={score:.2f} | tools={tools_str}] "
            f"{record.content} (plan: {record.plan_summary or 'n/a'})"
        )
    return "\n".join(lines)


def run_planning(
    state: OrchestratorState,
    llm: BaseChatModel | None = None,
    long_term_memory: LongTermMemoryStore | None = None,
    working_memory: WorkingMemoryStore | None = None,
) -> dict[str, Any]:
    """Retrieve relevant long-term memories, decompose user_request, and sync Redis working memory."""
    user_id = state.get("user_id") or "default_user"
    retrieved_tuples = (
        long_term_memory.query_memories(user_id=user_id, query=state["user_request"], top_k=5)
        if long_term_memory is not None
        else []
    )
    memory_context = _format_memories_for_prompt(retrieved_tuples)

    model = llm or get_llm("supervisor")
    structured_llm = model.with_structured_output(ExecutionPlan)
    modify_block = ""
    human_decision = str(state.get("human_decision") or "")
    if human_decision.startswith("MODIFY_PLAN:"):
        modify_block = f"\n\nHuman plan modification request:\n{human_decision}"

    plan: ExecutionPlan = structured_llm.invoke([
        SystemMessage(content=PLANNING_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"User request:\n{state['user_request']}\n\n"
                f"Relevant memories from past runs:\n{memory_context}"
                f"{modify_block}"
            )
        ),
    ])

    if working_memory is not None and state.get("task_id"):
        working_memory.save_plan(state["task_id"], plan)

    serialized_memories = [
        {"id": rec.id, "category": rec.category.value, "content": rec.content, "similarity": round(score, 3)}
        for rec, score in retrieved_tuples
    ]

    return {
        "plan": plan,
        "retrieved_memories": serialized_memories,
        "execution_trace": [
            {
                "node": "planning",
                "task_id": state.get("task_id"),
                "subtask_count": len(plan.subtasks),
                "subtask_ids": [s.id for s in plan.subtasks],
                "memories_retrieved": len(serialized_memories),
            }
        ],
    }


def planning_node(state: OrchestratorState) -> dict[str, Any]:
    """LangGraph node wrapper for task decomposition."""
    return run_planning(state)


def run_synthesis(
    state: OrchestratorState,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Combine all completed subtask outputs into a single coherent final_output."""
    model = llm or get_llm("supervisor")
    plan = state.get("plan")
    completed = state.get("completed_subtasks", {})

    sections: list[str] = []
    ordered_ids = [s.id for s in plan.subtasks] if plan else list(completed.keys())
    for subtask_id in ordered_ids:
        result = completed.get(subtask_id)
        if result is None:
            continue
        sections.append(
            f"### Subtask {subtask_id} (status={result.status}, confidence={result.confidence:.2f})\n"
            f"{result.output}"
        )

    human_note = state.get("human_decision")
    human_block = f"\n\nHuman operator guidance:\n{human_note}" if human_note else ""

    ai_message = model.invoke([
        SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Original user request:\n{state['user_request']}\n\n"
                f"Completed subtask results:\n" + ("\n\n".join(sections) or "None")
                + human_block
            )
        ),
    ])

    final_text = ai_message.content if isinstance(ai_message.content, str) else str(ai_message.content)
    return {
        "final_output": final_text,
        "execution_trace": [
            {
                "node": "synthesis",
                "task_id": state.get("task_id"),
                "synthesized_subtasks": len(sections),
            }
        ],
    }


def synthesis_node(state: OrchestratorState) -> dict[str, Any]:
    """LangGraph node wrapper for final answer synthesis."""
    return run_synthesis(state)


def delivery_node(state: OrchestratorState) -> dict[str, Any]:
    """Record final delivery checkpoint before exiting the workflow."""
    return {
        "execution_trace": [
            {
                "node": "delivery",
                "task_id": state.get("task_id"),
                "has_final_output": bool(state.get("final_output")),
                "completed_count": len(state.get("completed_subtasks", {})),
            }
        ]
    }

def run_delivery(
    state: OrchestratorState,
    long_term_memory: LongTermMemoryStore | None = None,
    working_memory: WorkingMemoryStore | None = None,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Persist extracted long-term memories to ChromaDB and clear Redis working memory."""
    records = []
    if long_term_memory is not None and state.get("task_id"):
        records = extract_memories_from_task(
            state,
            user_id=state.get("user_id") or "default_user",
            llm=llm,
        )
        long_term_memory.add_memories(records)

    if working_memory is not None and state.get("task_id"):
        working_memory.clear(state["task_id"])

    return {
        "execution_trace": [
            {
                "node": "delivery",
                "task_id": state.get("task_id"),
                "has_final_output": bool(state.get("final_output")),
                "completed_count": len(state.get("completed_subtasks", {})),
                "memories_saved": len(records),
            }
        ]
    }