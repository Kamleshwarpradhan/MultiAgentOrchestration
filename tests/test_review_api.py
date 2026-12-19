from __future__ import annotations

import time
from typing import Any
from uuid import uuid4

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from orchestrator.agents.specialists import SpecialistOutput
from orchestrator.api import create_app
from orchestrator.hitl import ApprovalQueueStore
from orchestrator.memory import ExtractedMemories, LongTermMemoryStore, MemoryManager
from orchestrator.state import ExecutionPlan, ReviewResult, SpecialistType, Subtask


class _ReviewApiEF(EmbeddingFunction[Documents]):
    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "review_api_ef"

    def __call__(self, input: Documents) -> Embeddings:
        return [[1.0 if "delete" in d.lower() else 0.3, 1.0] for d in input]


class _StubRunnable:
    def __init__(self, fn) -> None:
        self._fn = fn

    def invoke(self, messages: list) -> Any:
        return self._fn(messages)


class _ApiSupervisorLLM:
    def __init__(self, plan: ExecutionPlan) -> None:
        self._plan = plan

    def with_structured_output(self, schema: type) -> _StubRunnable:
        if schema is ExecutionPlan:
            return _StubRunnable(lambda _m: self._plan)
        if schema is ExtractedMemories:
            return _StubRunnable(lambda _m: ExtractedMemories(items=[]))
        raise AssertionError(f"Unexpected schema: {schema}")

    def invoke(self, messages: list) -> AIMessage:
        text = str(messages[-1].content)
        if "Human operator's question:" in text:
            return AIMessage(
                content=[
                    {
                        "type": "text",
                        "text": "Only temporary rows older than 90 days will be deleted.",
                        "extras": {"signature": "abc123signature"},
                    }
                ]
            )
        return AIMessage(
            content=[
                {
                    "type": "text",
                    "text": "Task completed and summarized.",
                    "extras": {"signature": "xyz789signature"},
                }
            ]
        )


class _ApiSpecialistLLM:
    def bind_tools(self, _tools: list) -> "_ApiSpecialistLLM":
        return self

    def invoke(self, _messages: list) -> AIMessage:
        return AIMessage(content="Specialist step done.")

    def with_structured_output(self, _schema: type) -> _StubRunnable:
        return _StubRunnable(
            lambda _m: SpecialistOutput(summary="Done safely", details="Deleted 3 tmp rows", confidence=0.92)
        )


class _ApiReviewerLLM:
    def with_structured_output(self, _schema: type) -> _StubRunnable:
        return _StubRunnable(
            lambda _m: ReviewResult(subtask_id="t1", approved=True, confidence=0.95, feedback="OK", issues=[])
        )


def test_review_api_run_ask_decide_and_past_decisions() -> None:
    store = LongTermMemoryStore(
        client=chromadb.EphemeralClient(),
        collection_name=f"rev_api_{uuid4().hex[:8]}",
        embedding_function=_ReviewApiEF(),
    )
    queue = ApprovalQueueStore()
    plan = ExecutionPlan(
        goal_summary="Delete stale temp rows safely",
        plan_confidence=0.88,
        reasoning="Matches temp cleanup request",
        subtasks=[
            Subtask(
                id="t1",
                description="Delete stale temp rows",
                assigned_specialist=SpecialistType.CODE_EXECUTION,
                dependencies=[],
                required_input=[],
                expected_output_format=["summary"],
                estimated_complexity="medium",
            )
        ],
    )
    app = create_app(
        store=store,
        manager=MemoryManager(store),
        approval_queue=queue,
        supervisor_llm=_ApiSupervisorLLM(plan),  # type: ignore[arg-type]
        specialist_llm=_ApiSpecialistLLM(),  # type: ignore[arg-type]
        reviewer_llm=_ApiReviewerLLM(),  # type: ignore[arg-type]
    )
    client = TestClient(app)

    # 1. Start task -> sensitive deletion triggers APPROVE_PLAN pause
    run_res = client.post(
        "/tasks/run",
        json={"user_request": "Delete stale temp rows", "user_id": "alice"},
    )
    assert run_res.status_code == 200
    run_data = run_res.json()
    assert run_data["status"] == "pending_review"
    review_id = run_data["pending_review_id"]
    assert review_id is not None

    # 2. Check task status and queue endpoints
    task_res = client.get(f"/tasks/{run_data['task_id']}")
    assert task_res.status_code == 200
    assert task_res.json()["task"]["status"] == "pending_review"

    queue_items = client.get("/reviews/queue", params={"status": "pending", "user_id": "alice"}).json()
    assert len(queue_items) == 1
    assert queue_items[0]["review_id"] == review_id

    # 3. Ask clarifying question before deciding
    ask_res = client.post(
        f"/reviews/{review_id}/ask",
        json={"question": "Which rows will be deleted?"},
    )
    assert ask_res.status_code == 200
    chat = ask_res.json()["chat_history"]
    assert len(chat) == 2
    assert chat[0]["role"] == "human"
    assert chat[1]["message"] == "Only temporary rows older than 90 days will be deleted."
    assert run_data["plan"] is not None
    assert run_data["plan"]["subtasks"][0]["id"] == "t1"

    # 4. Decide -> APPROVE -> resumes graph to completion and records decision in ChromaDB
    decide_res = client.post(
        f"/reviews/{review_id}/decide",
        json={"action": "approve", "note": "Verified temp scope, proceed"},
    )
    assert decide_res.status_code == 200
    decided = decide_res.json()
    assert decided["review"]["status"] == "resolved"
    assert decided["review"]["human_action"] == "approve"
    assert decided["task"]["status"] == "completed"
    assert decided["task"]["final_output"] == "Task completed and summarized."
    assert "t1" in decided["task"]["completed_subtasks"]

    # Resolving twice returns 400; unknown review returns 404
    assert client.post(f"/reviews/{review_id}/decide", json={"action": "reject"}).status_code == 400
    assert client.get("/reviews/missing").status_code == 404
    assert client.get("/tasks/missing").status_code == 404

    # 5. Next similar task automatically shows past decision in its ApprovalItem!
    run2 = client.post(
        "/tasks/run",
        json={"user_request": "Delete stale temp rows again", "user_id": "alice"},
    ).json()
    item2 = client.get(f"/reviews/{run2['pending_review_id']}").json()
    assert len(item2["past_decisions"]) >= 1
    assert "Human decision (approve)" in item2["past_decisions"][0]["content"]


def test_review_api_async_start_and_decide_polling() -> None:
    store = LongTermMemoryStore(
        client=chromadb.EphemeralClient(),
        collection_name=f"rev_async_{uuid4().hex[:8]}",
        embedding_function=_ReviewApiEF(),
    )
    queue = ApprovalQueueStore()
    plan = ExecutionPlan(
        goal_summary="Delete stale temp rows safely",
        plan_confidence=0.88,
        reasoning="Matches temp cleanup request",
        subtasks=[
            Subtask(
                id="t1",
                description="Delete stale temp rows",
                assigned_specialist=SpecialistType.CODE_EXECUTION,
                dependencies=[],
                required_input=[],
                expected_output_format=["summary"],
                estimated_complexity="medium",
            )
        ],
    )
    app = create_app(
        store=store,
        manager=MemoryManager(store),
        approval_queue=queue,
        supervisor_llm=_ApiSupervisorLLM(plan),  # type: ignore[arg-type]
        specialist_llm=_ApiSpecialistLLM(),  # type: ignore[arg-type]
        reviewer_llm=_ApiReviewerLLM(),  # type: ignore[arg-type]
    )
    client = TestClient(app)

    started = client.post(
        "/tasks/start",
        json={"user_request": "Delete stale temp rows", "user_id": "alice"},
    ).json()
    task_id = started["task_id"]

    # Poll until paused for review
    task_state = started
    for _ in range(50):
        task_state = client.get(f"/tasks/{task_id}").json()["task"]
        if task_state["status"] != "running":
            break
        time.sleep(0.02)

    assert task_state["status"] == "pending_review"
    review_id = task_state["pending_review_id"]
    assert review_id is not None

    # Resume asynchronously
    resumed = client.post(
        f"/reviews/{review_id}/decide_start",
        json={"action": "approve", "note": "Async approve"},
    ).json()
    assert resumed["task_id"] == task_id

    for _ in range(50):
        task_state = client.get(f"/tasks/{task_id}").json()["task"]
        if task_state["status"] != "running":
            break
        time.sleep(0.02)

    assert task_state["status"] == "completed"
    assert task_state["final_output"] == "Task completed and summarized."


def test_review_api_attaches_langfuse_callback_when_enabled(monkeypatch) -> None:
    from orchestrator.api import review_api

    captured_configs: list[dict[str, Any]] = []
    flushed = {"count": 0}
    sentinel_handler = object()

    class _RecordingGraph:
        def invoke(self, _inp: Any, config: dict[str, Any]) -> dict[str, Any]:
            captured_configs.append(config)
            return {"final_output": "OK", "execution_trace": []}

    monkeypatch.setattr(review_api, "get_langfuse_callback", lambda: sentinel_handler)
    monkeypatch.setattr(review_api, "flush_langfuse", lambda: flushed.__setitem__("count", flushed["count"] + 1))

    app = create_app(compiled_graph=_RecordingGraph())
    client = TestClient(app)

    res = client.post("/tasks/run", json={"user_request": "Check trace callback", "user_id": "alice"})
    assert res.status_code == 200
    assert captured_configs[0]["callbacks"] == [sentinel_handler]
    assert flushed["count"] == 1
