from __future__ import annotations

import json
from typing import Any, Callable, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from orchestrator.graph import build_graph
from orchestrator.hitl import ApprovalItem, ApprovalQueueStore, HumanAction
from orchestrator.llm import get_llm
from orchestrator.memory import LongTermMemoryStore, MemoryCategory, MemoryRecord, WorkingMemoryStore


class RunTaskRequest(BaseModel):
    user_request: str = Field(min_length=1)
    user_id: str = "default_user"
    require_human_review: bool = False


class TaskStatusResponse(BaseModel):
    task_id: str
    thread_id: str
    user_id: str
    user_request: str
    status: Literal["pending_review", "completed"]
    pending_review_id: str | None = None
    final_output: str | None = None
    execution_trace: list[dict[str, Any]] = Field(default_factory=list)


class ClarifyQuestionRequest(BaseModel):
    question: str = Field(min_length=1)


class DecideReviewRequest(BaseModel):
    action: HumanAction
    note: str = ""


def create_review_router(
    approval_queue: ApprovalQueueStore | None = None,
    long_term_memory: LongTermMemoryStore | None = None,
    working_memory: WorkingMemoryStore | None = None,
    compiled_graph: Any | None = None,
    supervisor_llm: BaseChatModel | None = None,
    specialist_llm: BaseChatModel | None = None,
    reviewer_llm: BaseChatModel | None = None,
    chat_llm: BaseChatModel | None = None,
    store_getter: Callable[[], LongTermMemoryStore] | None = None,
) -> APIRouter:
    """Create FastAPI routes for running tasks, viewing the review queue, clarifying Q&A, and deciding."""
    router = APIRouter(tags=["hitl-reviews"])
    queue = approval_queue or ApprovalQueueStore()
    tasks_by_id: dict[str, TaskStatusResponse] = {}
    graph_holder: dict[str, Any] = {"graph": compiled_graph}

    def _get_ltm() -> LongTermMemoryStore | None:
        if long_term_memory is not None:
            return long_term_memory
        if store_getter is not None:
            return store_getter()
        return None

    def _get_graph() -> Any:
        if graph_holder["graph"] is None:
            graph_holder["graph"] = build_graph(
                supervisor_llm=supervisor_llm,
                specialist_llm=specialist_llm,
                reviewer_llm=reviewer_llm,
                working_memory=working_memory,
                long_term_memory=_get_ltm(),
                approval_queue=queue,
            )
        return graph_holder["graph"]

    def _to_task_response(
        task_id: str,
        thread_id: str,
        user_id: str,
        user_request: str,
        result: dict[str, Any],
    ) -> TaskStatusResponse:
        is_paused = "__interrupt__" in result
        pending = queue.list_items(status="pending", user_id=user_id)
        pending_for_task = [p for p in pending if p.task_id == task_id]
        resp = TaskStatusResponse(
            task_id=task_id,
            thread_id=thread_id,
            user_id=user_id,
            user_request=user_request,
            status="pending_review" if is_paused else "completed",
            pending_review_id=pending_for_task[0].review_id if (is_paused and pending_for_task) else None,
            final_output=result.get("final_output"),
            execution_trace=list(result.get("execution_trace", [])),
        )
        tasks_by_id[task_id] = resp
        return resp

    @router.post("/tasks/run", response_model=TaskStatusResponse)
    def run_task(body: RunTaskRequest) -> TaskStatusResponse:
        """Start a new multi-agent task run; pauses if an escalation trigger fires."""
        task_id = uuid4().hex[:8]
        thread_id = f"thread-{task_id}"
        graph = _get_graph()

        result = graph.invoke(
            {
                "task_id": task_id,
                "user_id": body.user_id,
                "user_request": body.user_request,
                "require_human_review": body.require_human_review,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        return _to_task_response(task_id, thread_id, body.user_id, body.user_request, result)

    @router.get("/tasks/{task_id}")
    def get_task_status(task_id: str) -> dict[str, Any]:
        """Return task status, execution trace, and live Redis working-memory snapshot (if enabled)."""
        task = tasks_by_id.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        snapshot = working_memory.get_snapshot(task_id) if working_memory is not None else None
        return {"task": task.model_dump(), "working_memory": snapshot}

    @router.get("/reviews/queue", response_model=list[ApprovalItem])
    def list_review_queue(
        status: str | None = Query(default=None),
        user_id: str | None = Query(default=None),
    ) -> list[ApprovalItem]:
        """List approval items and notifications, optionally filtered by status and user_id."""
        return queue.list_items(status=status, user_id=user_id)

    @router.get("/reviews/{review_id}", response_model=ApprovalItem)
    def get_review_item(review_id: str) -> ApprovalItem:
        """Fetch one ApprovalItem with full context, memories, past decisions, and chat history."""
        item = queue.get(review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Review item not found")
        return item

    @router.post("/reviews/{review_id}/ask", response_model=ApprovalItem)
    def ask_clarifying_question(review_id: str, body: ClarifyQuestionRequest) -> ApprovalItem:
        """Let the human operator ask the agent clarifying questions before deciding."""
        item = queue.get(review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Review item not found")

        queue.append_chat(review_id, "human", body.question)
        model = chat_llm or supervisor_llm or get_llm("supervisor")

        context_prompt = (
            f"Task request: {item.user_request}\n"
            f"Stage: {item.stage} | Approval level: {item.level.value}\n"
            f"Escalation reasons: {'; '.join(item.reasons)}\n"
            f"Proposed action: {item.proposed_action}\n"
            f"Agent reasoning: {item.agent_reasoning}\n"
            f"Plan: {json.dumps(item.plan, default=str)}\n"
            f"Completed subtasks: {json.dumps(item.completed_subtasks, default=str)}\n"
            f"Prior Q&A: {json.dumps(item.chat_history, default=str)}\n\n"
            f"Human operator's question: {body.question}"
        )
        reply = model.invoke([
            SystemMessage(
                content=(
                    "You are the Supervisor Agent answering a human reviewer's clarifying question "
                    "about a paused task. Be concise, honest about uncertainty, and grounded in the context."
                )
            ),
            HumanMessage(content=context_prompt),
        ])
        answer_text = reply.content if isinstance(reply.content, str) else str(reply.content)
        return queue.append_chat(review_id, "agent", answer_text)

    @router.post("/reviews/{review_id}/decide")
    def decide_review(review_id: str, body: DecideReviewRequest) -> dict[str, Any]:
        """Submit approve/modify/reject/take_over, resume the paused LangGraph thread, and record decision."""
        item = queue.get(review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Review item not found")
        if item.status == "resolved":
            raise HTTPException(status_code=400, detail="Review item is already resolved")
        if item.status == "notified":
            raise HTTPException(status_code=400, detail="Non-blocking notifications do not require a decision")

        task = tasks_by_id.get(item.task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Associated task not found")

        result = _get_graph().invoke(
            Command(resume={"action": body.action.value, "note": body.note}),
            config={"configurable": {"thread_id": task.thread_id}},
        )

        ltm = _get_ltm()
        if ltm is not None:
            ltm.add_memories([
                MemoryRecord(
                    user_id=item.user_id,
                    task_id=item.task_id,
                    category=MemoryCategory.TASK_OUTCOME,
                    content=(
                        f"Human decision ({body.action.value}) on '{item.user_request}': "
                        f"{body.note or 'No additional note.'}"
                    ),
                    plan_summary=item.proposed_action,
                    worked=body.action != HumanAction.REJECT,
                )
            ])

        updated_task = _to_task_response(
            task.task_id,
            task.thread_id,
            task.user_id,
            task.user_request,
            result,
        )
        return {"review": queue.get(review_id), "task": updated_task}

    return router


    @router.get("/tasks/{task_id}")
    def get_task_status(task_id: str) -> dict[str, Any]:
        """Return task status, execution trace, and live Redis working-memory snapshot (if enabled)."""
        task = tasks_by_id.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        snapshot = working_memory.get_snapshot(task_id) if working_memory is not None else None
        return {"task": task.model_dump(), "working_memory": snapshot}

    @router.get("/reviews/queue", response_model=list[ApprovalItem])
    def list_review_queue(
        status: str | None = Query(default=None),
        user_id: str | None = Query(default=None),
    ) -> list[ApprovalItem]:
        """List approval items and notifications, optionally filtered by status and user_id."""
        return queue.list_items(status=status, user_id=user_id)

    @router.get("/reviews/{review_id}", response_model=ApprovalItem)
    def get_review_item(review_id: str) -> ApprovalItem:
        """Fetch one ApprovalItem with full context, memories, past decisions, and chat history."""
        item = queue.get(review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Review item not found")
        return item

    @router.post("/reviews/{review_id}/ask", response_model=ApprovalItem)
    def ask_clarifying_question(review_id: str, body: ClarifyQuestionRequest) -> ApprovalItem:
        """Let the human operator ask the agent clarifying questions before deciding."""
        item = queue.get(review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Review item not found")

        queue.append_chat(review_id, "human", body.question)
        model = chat_llm or supervisor_llm or get_llm("supervisor")

        context_prompt = (
            f"Task request: {item.user_request}\n"
            f"Stage: {item.stage} | Approval level: {item.level.value}\n"
            f"Escalation reasons: {'; '.join(item.reasons)}\n"
            f"Proposed action: {item.proposed_action}\n"
            f"Agent reasoning: {item.agent_reasoning}\n"
            f"Plan: {json.dumps(item.plan, default=str)}\n"
            f"Completed subtasks: {json.dumps(item.completed_subtasks, default=str)}\n"
            f"Prior Q&A: {json.dumps(item.chat_history, default=str)}\n\n"
            f"Human operator's question: {body.question}"
        )
        reply = model.invoke([
            SystemMessage(
                content=(
                    "You are the Supervisor Agent answering a human reviewer's clarifying question "
                    "about a paused task. Be concise, honest about uncertainty, and grounded in the context."
                )
            ),
            HumanMessage(content=context_prompt),
        ])
        answer_text = reply.content if isinstance(reply.content, str) else str(reply.content)
        return queue.append_chat(review_id, "agent", answer_text)

    @router.post("/reviews/{review_id}/decide")
    def decide_review(review_id: str, body: DecideReviewRequest) -> dict[str, Any]:
        """Submit approve/modify/reject/take_over, resume the paused LangGraph thread, and record decision."""
        item = queue.get(review_id)
        if item is None:
            raise HTTPException(status_code=404, detail="Review item not found")
        if item.status == "resolved":
            raise HTTPException(status_code=400, detail="Review item is already resolved")
        if item.status == "notified":
            raise HTTPException(status_code=400, detail="Non-blocking notifications do not require a decision")

        task = tasks_by_id.get(item.task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Associated task not found")

        result = _get_graph().invoke(
            Command(resume={"action": body.action.value, "note": body.note}),
            config={"configurable": {"thread_id": task.thread_id}},
        )

        ltm = _get_ltm()
        if ltm is not None:
            ltm.add_memories([
                MemoryRecord(
                    user_id=item.user_id,
                    task_id=item.task_id,
                    category=MemoryCategory.TASK_OUTCOME,
                    content=(
                        f"Human decision ({body.action.value}) on '{item.user_request}': "
                        f"{body.note or 'No additional note.'}"
                    ),
                    plan_summary=item.proposed_action,
                    worked=body.action != HumanAction.REJECT,
                )
            ])

        updated_task = _to_task_response(
            task.task_id,
            task.thread_id,
            task.user_id,
            task.user_request,
            result,
        )
        return {"review": queue.get(review_id), "task": updated_task}

    return router