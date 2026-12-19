from __future__ import annotations

import json
import threading
from typing import Any, Callable, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from orchestrator.graph import build_graph
from orchestrator.hitl import ApprovalItem, ApprovalQueueStore, HumanAction
from orchestrator.llm import extract_message_text, get_llm
from orchestrator.memory import LongTermMemoryStore, MemoryCategory, MemoryRecord, WorkingMemoryStore
from orchestrator.observability import flush_langfuse, get_langfuse_callback


class RunTaskRequest(BaseModel):
    user_request: str = Field(min_length=1)
    user_id: str = "default_user"
    require_human_review: bool = False


class TaskStatusResponse(BaseModel):
    task_id: str
    thread_id: str
    user_id: str
    user_request: str
    status: Literal["running", "pending_review", "completed", "failed"]
    pending_review_id: str | None = None
    error: str | None = None
    plan: dict[str, Any] | None = None
    completed_subtasks: dict[str, Any] = Field(default_factory=dict)
    review_results: dict[str, Any] = Field(default_factory=dict)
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
        forced_status: Literal["running", "pending_review", "completed", "failed"] | None = None,
        error: str | None = None,
    ) -> TaskStatusResponse:
        is_paused = "__interrupt__" in result
        pending = queue.list_items(status="pending", user_id=user_id)
        pending_for_task = [p for p in pending if p.task_id == task_id]

        plan_obj = result.get("plan")
        plan_dict = plan_obj.model_dump() if hasattr(plan_obj, "model_dump") else plan_obj
        completed_dict = {
            k: (v.model_dump() if hasattr(v, "model_dump") else v)
            for k, v in (result.get("completed_subtasks") or {}).items()
        }
        reviews_dict = {
            k: (v.model_dump() if hasattr(v, "model_dump") else v)
            for k, v in (result.get("review_results") or {}).items()
        }

        computed_status: Literal["running", "pending_review", "completed", "failed"] = (
            forced_status or ("pending_review" if is_paused else "completed")
        )
        resp = TaskStatusResponse(
            task_id=task_id,
            thread_id=thread_id,
            user_id=user_id,
            user_request=user_request,
            status=computed_status,
            pending_review_id=(
                pending_for_task[0].review_id
                if (computed_status == "pending_review" and pending_for_task)
                else None
            ),
            error=error,
            plan=plan_dict,
            completed_subtasks=completed_dict,
            review_results=reviews_dict,
            final_output=result.get("final_output"),
            execution_trace=list(result.get("execution_trace", [])),
        )
        tasks_by_id[task_id] = resp
        return resp

    def _build_run_config(thread_id: str, task_id: str, user_id: str) -> tuple[dict[str, Any], bool]:
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "metadata": {"task_id": task_id, "user_id": user_id},
        }
        handler = get_langfuse_callback()
        if handler is not None:
            config["callbacks"] = [handler]
            return config, True
        return config, False

    def _run_stream_in_background(
        task_id: str,
        thread_id: str,
        user_id: str,
        user_request: str,
        graph_input: Any,
    ) -> None:
        latest_state: dict[str, Any] = {}
        config, traced = _build_run_config(thread_id, task_id, user_id)
        try:
            graph = _get_graph()
            for chunk in graph.stream(
                graph_input,
                config=config,
                stream_mode="values",
            ):
                if isinstance(chunk, dict):
                    latest_state = chunk
                    is_interrupt = "__interrupt__" in chunk
                    _to_task_response(
                        task_id,
                        thread_id,
                        user_id,
                        user_request,
                        latest_state,
                        forced_status="pending_review" if is_interrupt else "running",
                    )

            is_paused = "__interrupt__" in latest_state
            _to_task_response(
                task_id,
                thread_id,
                user_id,
                user_request,
                latest_state,
                forced_status="pending_review" if is_paused else "completed",
            )
        except Exception as exc:
            _to_task_response(
                task_id,
                thread_id,
                user_id,
                user_request,
                latest_state,
                forced_status="failed",
                error=str(exc),
            )
        finally:
            if traced:
                flush_langfuse()

    @router.post("/tasks/start", response_model=TaskStatusResponse)
    def start_task_async(body: RunTaskRequest) -> TaskStatusResponse:
        """Start a task in the background so the UI can poll live step-by-step progress."""
        task_id = uuid4().hex[:8]
        thread_id = f"thread-{task_id}"
        initial = _to_task_response(
            task_id,
            thread_id,
            body.user_id,
            body.user_request,
            {},
            forced_status="running",
        )
        thread = threading.Thread(
            target=_run_stream_in_background,
            args=(
                task_id,
                thread_id,
                body.user_id,
                body.user_request,
                {
                    "task_id": task_id,
                    "user_id": body.user_id,
                    "user_request": body.user_request,
                    "require_human_review": body.require_human_review,
                },
            ),
            daemon=True,
        )
        thread.start()
        return initial

    @router.post("/tasks/run", response_model=TaskStatusResponse)
    def run_task(body: RunTaskRequest) -> TaskStatusResponse:
        """Start a new multi-agent task run; pauses if an escalation trigger fires."""
        task_id = uuid4().hex[:8]
        thread_id = f"thread-{task_id}"
        graph = _get_graph()
        config, traced = _build_run_config(thread_id, task_id, body.user_id)

        try:
            result = graph.invoke(
                {
                    "task_id": task_id,
                    "user_id": body.user_id,
                    "user_request": body.user_request,
                    "require_human_review": body.require_human_review,
                },
                config=config,
            )
            return _to_task_response(task_id, thread_id, body.user_id, body.user_request, result)
        finally:
            if traced:
                flush_langfuse()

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
        handler = get_langfuse_callback()
        invoke_kwargs: dict[str, Any] = {}
        if handler is not None and chat_llm is None and supervisor_llm is None:
            invoke_kwargs["config"] = {"callbacks": [handler]}
        try:
            reply = model.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are the Supervisor Agent answering a human reviewer's clarifying question "
                            "about a paused task. Be concise, honest about uncertainty, and grounded in the context."
                        )
                    ),
                    HumanMessage(content=context_prompt),
                ],
                **invoke_kwargs,
            )
        finally:
            if handler is not None and invoke_kwargs:
                flush_langfuse()
        answer_text = extract_message_text(reply)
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

        config, traced = _build_run_config(task.thread_id, task.task_id, task.user_id)
        try:
            result = _get_graph().invoke(
                Command(resume={"action": body.action.value, "note": body.note}),
                config=config,
            )
        finally:
            if traced:
                flush_langfuse()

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

    @router.post("/reviews/{review_id}/decide_start", response_model=TaskStatusResponse)
    def decide_review_async(review_id: str, body: DecideReviewRequest) -> TaskStatusResponse:
        """Submit human decision and resume execution in the background for live polling."""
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

        running_task = task.model_copy(update={"status": "running", "pending_review_id": None, "error": None})
        tasks_by_id[task.task_id] = running_task

        thread = threading.Thread(
            target=_run_stream_in_background,
            args=(
                task.task_id,
                task.thread_id,
                task.user_id,
                task.user_request,
                Command(resume={"action": body.action.value, "note": body.note}),
            ),
            daemon=True,
        )
        thread.start()
        return running_task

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
        handler = get_langfuse_callback()
        invoke_kwargs: dict[str, Any] = {}
        if handler is not None and chat_llm is None and supervisor_llm is None:
            invoke_kwargs["config"] = {"callbacks": [handler]}
        try:
            reply = model.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are the Supervisor Agent answering a human reviewer's clarifying question "
                            "about a paused task. Be concise, honest about uncertainty, and grounded in the context."
                        )
                    ),
                    HumanMessage(content=context_prompt),
                ],
                **invoke_kwargs,
            )
        finally:
            if handler is not None and invoke_kwargs:
                flush_langfuse()
        answer_text = extract_message_text(reply)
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

        config, traced = _build_run_config(task.thread_id, task.task_id, task.user_id)
        try:
            result = _get_graph().invoke(
                Command(resume={"action": body.action.value, "note": body.note}),
                config=config,
            )
        finally:
            if traced:
                flush_langfuse()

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

    @router.post("/reviews/{review_id}/decide_start", response_model=TaskStatusResponse)
    def decide_review_async(review_id: str, body: DecideReviewRequest) -> TaskStatusResponse:
        """Submit human decision and resume execution in the background for live polling."""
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

        running_task = task.model_copy(update={"status": "running", "pending_review_id": None, "error": None})
        tasks_by_id[task.task_id] = running_task

        thread = threading.Thread(
            target=_run_stream_in_background,
            args=(
                task.task_id,
                task.thread_id,
                task.user_id,
                task.user_request,
                Command(resume={"action": body.action.value, "note": body.note}),
            ),
            daemon=True,
        )
        thread.start()
        return running_task

    return router