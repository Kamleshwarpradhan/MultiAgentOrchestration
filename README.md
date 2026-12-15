# Multi-Agent Orchestration System

A dependency-aware, quality-gated multi-agent orchestration framework built with **LangGraph**, **LangChain**, **Pydantic**, and **Google Gemini**. A Supervisor agent decomposes complex requests into a validated task DAG, dispatches independent subtasks in parallel to role-restricted Specialist agents, validates every result through a structured **Reviewer (LLM-as-Judge)** agent, and escalates low-confidence or repeatedly failing tasks to a human operator.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [What Has Been Built (Phase 1)](#what-has-been-built-phase-1)
  - [1. Graph State & DAG Validation](#1-graph-state--dag-validation)
  - [2. Agent Roles](#2-agent-roles)
  - [3. Tool Registry & Sandboxed Built-in Tools](#3-tool-registry--sandboxed-built-in-tools)
  - [4. Observability & Execution Tracing](#4-observability--execution-tracing)
  - [5. Configuration & Offline Demo Runner](#5-configuration--offline-demo-runner)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation & Environment Setup](#installation--environment-setup)
  - [Running the Demo & Live CLI](#running-the-demo--live-cli)
  - [Running Tests](#running-tests)
- [Future Scope](#future-scope)

---

## Architecture Overview

Execution flows through a compiled LangGraph `StateGraph` with wave-based parallel execution (`Send`), automated retry-with-feedback loops, and human-in-the-loop checkpoints (`interrupt`):

```mermaid
flowchart TD
    START([START]) --> intake[intake_node]
    intake --> planning["planning (Supervisor)"]
    planning --> dispatch{_dispatch_from_plan}

    dispatch -- "Ready Wave (parallel Send)" --> specialist["specialist (Tool Loop)"]
    dispatch -- "No Subtasks" --> synthesis["synthesis (Supervisor)"]

    specialist --> review["review (Reviewer / LLM-as-Judge)"]
    review --> route{_route_after_review}

    route -- "Retries left or next wave ready" --> specialist
    route -- "Retries exhausted or low confidence" --> human["human_escalation (interrupt)"]
    route -- "All subtasks approved" --> synthesis

    human --> synthesis
    synthesis --> delivery[delivery_node]
    delivery --> END([END])
```

---

## What Has Been Built (Phase 1)

### 1. Graph State & DAG Validation
Implemented in [`src/orchestrator/state.py`](src/orchestrator/state.py) and [`src/orchestrator/graph.py`](src/orchestrator/graph.py):

- **Typed Orchestration State (`OrchestratorState`):** Tracks `task_id`, `user_request`, `plan`, `completed_subtasks`, `review_results`, `retry_count`, escalation flags/decisions, `final_output`, and an append-only `execution_trace`. Parallel branch updates merge deterministically via `merge_dicts` and `operator.add`.
- **DAG Validation (`ExecutionPlan`):** Enforces unique subtask IDs, verifies that all declared dependencies exist, and runs a 3-color DFS cycle-detection check at validation time before any specialist is dispatched.
- **Wave-Based Parallel Dispatch:** `_get_subtasks_to_dispatch` prioritizes failed/rejected subtasks that still have retries remaining (`attempts < settings.max_retries`), then schedules the next wave of unapproved subtasks whose dependencies are all approved using LangGraph `Send`.
- **Checkpointing & Interrupts:** Compiled with LangGraph `MemorySaver` and `JsonPlusSerializer` (explicitly allowlisting the orchestrator Pydantic/Enum types) to support pausing at `human_escalation_node` via `interrupt()` and resuming via `Command(resume=...)`.

### 2. Agent Roles
Implemented in [`src/orchestrator/agents/`](src/orchestrator/agents) and [`src/orchestrator/llm.py`](src/orchestrator/llm.py):

- **LLM Factory (`get_llm`):** Configures role-specific `ChatGoogleGenerativeAI` clients (`supervisor_model` defaults to `gemini-2.5-pro`; `specialist_model` and `reviewer_model` default to `gemini-2.5-flash`).
- **Supervisor (`supervisor.py`):**
  - `intake_node`: Normalizes and validates `user_request` and initializes task state.
  - `run_planning`: Produces a structured `ExecutionPlan` decomposing the goal into subtasks assigned to `research`, `data_analysis`, `writing`, or `code_execution`.
  - `run_synthesis`: Combines verified subtask outputs (and any `human_decision` guidance) into the final user-facing response.
  - `delivery_node`: Records final completion metrics in `execution_trace`.
- **Specialists (`specialists.py`):**
  - Role-scoped system prompts for `RESEARCH`, `DATA_ANALYSIS`, `WRITING`, and `CODE_EXECUTION`.
  - Context builder injects completed dependency outputs and any prior failure errors or reviewer rejection feedback on retries.
  - Bounded tool-calling loop (`max_steps=5`) followed by structured `SpecialistOutput` extraction (`summary`, `details`, `confidence`).
- **Reviewer / LLM-as-Judge (`reviewer.py`):**
  - Fast-path rejection when a specialist execution fails (`status == "Failed"`), avoiding unnecessary LLM calls.
  - Evaluates completed outputs against the subtask description and expected format using structured `ReviewResult` (`approved`, `confidence`, `feedback`, `issues`).
  - Evaluates effective confidence (`min(result.confidence, review.confidence)`) and triggers `needs_human_escalation` if retries are exhausted or approved confidence is below `settings.confidence_threshold` (default `0.6`).

### 3. Tool Registry & Sandboxed Built-in Tools
Implemented in [`src/orchestrator/tools/registry.py`](src/orchestrator/tools/registry.py) and [`src/orchestrator/tools/builtin.py`](src/orchestrator/tools/builtin.py):

- **Central `ToolRegistry`:**
  - Thread-safe tool registration (`threading.Lock`) with duplicate-name guards.
  - **Role-Based Access Control (RBAC):** Each `ToolDefinition` restricts which `SpecialistType` roles can invoke it.
  - **Rate Limiting:** Per-tool 60-second sliding-window rate limiter (`deque`).
  - **Schema Validation & Audit Logging:** Validates both inputs and outputs with Pydantic models and records a `ToolInvocationLog` (tool name, agent, inputs, outputs, latency in ms, success/error, timestamp) for every call.
  - **LangChain Bridge:** `to_langchain_tools(specialist)` adapts only permitted tools into `StructuredTool` instances with error handling.
- **Built-in Tools (`build_default_registry`):**
  - `web_search` (`research`): Queries the DuckDuckGo Instant Answer API (configurable `search_fn` injection for testing).
  - `file_read` (all specialists) & `file_write` (`writing`, `code_execution`): UTF-8 file I/O confined to `sandbox_dir` with path-traversal protection.
  - `code_execution` (`code_execution`, `data_analysis`): Runs Python snippets in an isolated subprocess (`python -I -c ...`) inside `sandbox_dir` with a restricted `PATH` environment, configurable timeout (`1–10s`), and truncated stdout/stderr (`10,000` chars).
  - `database_query` (`data_analysis`): Connects to SQLite in read-only URI mode (`?mode=ro`), enforces single-statement `SELECT`/`WITH` queries, and caps fetched rows at 200. Automatically seeds a sample `metrics` table in `sandbox/orchestrator.db` if absent.
  - `api_call` (`research`, `data_analysis`): Validates HTTP/HTTPS URLs and executes `GET`/`POST` requests via `httpx`.

### 4. Observability & Execution Tracing
Implemented in [`src/orchestrator/observability.py`](src/orchestrator/observability.py):

- **Local Traces & Audit Logs:** Every node appends structured events to `OrchestratorState["execution_trace"]`, and `ToolRegistry.get_logs()` exposes filterable per-tool invocation logs with latency measurements.
- **Langfuse Integration:** `get_langfuse_callback()` and `flush_langfuse()` attach a LangChain `CallbackHandler` automatically whenever `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured in `.env`.

### 5. Configuration & Offline Demo Runner
Implemented in [`src/orchestrator/config.py`](src/orchestrator/config.py) and [`examples/run_phase1.py`](examples/run_phase1.py):

- **Environment Config (`AppSettings`):** Loaded via `pydantic-settings` from `.env` (see [`.env.example`](.env.example)).
- **Rich CLI Runner (`examples/run_phase1.py`):** Supports both live Gemini execution and an offline `--demo` mode with scripted LLM stubs + real sandboxed tools, `--escalate` to simulate low-confidence human escalation, and `--auto-approve` for non-interactive scripts. Renders Rich tables for the Execution Plan, Final Output, Execution Trace, and ToolRegistry Audit Log.

---

## Project Structure

```text
MultiAgentOrchestration/
├── .env.example                    # Environment variable template
├── examples/
│   └── run_phase1.py               # CLI runner (live mode & offline --demo mode)
├── sandbox/                        # Runtime sandbox (auto-seeded SQLite DB & outputs)
├── src/
│   └── orchestrator/
│       ├── __init__.py
│       ├── config.py               # AppSettings (models, thresholds, Langfuse, sandbox)
│       ├── graph.py                # StateGraph assembly, routing, human escalation
│       ├── llm.py                  # Role-based Gemini LLM factory
│       ├── observability.py        # Optional Langfuse callback handler & flush
│       ├── state.py                # Pydantic schemas, DAG cycle check, OrchestratorState
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── reviewer.py         # Reviewer (LLM-as-Judge) & escalation evaluation
│       │   ├── specialists.py      # Specialist tool-calling loop & prompt builder
│       │   └── supervisor.py       # Intake, planning, synthesis, delivery nodes
│       └── tools/
│           ├── __init__.py
│           ├── builtin.py          # 6 sandboxed built-in tools + SQLite seeder
│           └── registry.py         # RBAC, rate limits, schema validation, audit logs
└── tests/
    ├── test_graph.py               # Parallel waves, retries, feedback, interrupt/resume
    ├── test_observability.py       # Langfuse callback configuration tests
    ├── test_specialists.py         # Tool loop, disallowed tools, max_steps, state updates
    ├── test_supervisor.py          # LLM factory & supervisor node flow tests
    └── test_tool_registry.py       # RBAC, rate limiting, sandbox & SQL security tests
```

---

## Getting Started

### Prerequisites

- **Python 3.13+** (verified with Python 3.13.1 in `.venv`)
- A **Google Gemini API key** (only required for live LLM runs; `--demo` mode and `pytest` run completely offline)
- Optional **Langfuse** keys for remote trace ingestion

### Installation & Environment Setup

1. Clone the repository and activate the virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
2. Install runtime and dev dependencies (`langgraph`, `langchain-core`, `langchain-google-genai`, `pydantic`, `pydantic-settings`, `httpx`, `rich`, `langfuse`, `pytest`).
3. Create your local `.env` from [`.env.example`](.env.example):
   ```bash
   cp .env.example .env
   ```
   Fill in `gemini_api_key` (and optionally `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`) if running live models.

### Running the Demo & Live CLI

Run the **offline demo** (uses scripted LLM stubs with the real SQLite database and sandbox file I/O):
```bash
PYTHONPATH=src .venv/bin/python examples/run_phase1.py --demo
```

Simulate **human-in-the-loop escalation** on low confidence:
```bash
PYTHONPATH=src .venv/bin/python examples/run_phase1.py --demo --escalate
```

Auto-approve the escalation prompt (useful for CI/scripts):
```bash
PYTHONPATH=src .venv/bin/python examples/run_phase1.py --demo --escalate --auto-approve
```

Run with **live Gemini models** (requires `gemini_api_key` in `.env`):
```bash
PYTHONPATH=src .venv/bin/python examples/run_phase1.py "Analyze the metrics database and write a brief summary report."
```

### Running Tests

The test suite covers graph routing, retries, human escalation interrupts, RBAC, rate limiting, sandbox security, specialist loops, and Langfuse callbacks using offline mock LLMs:

```bash
PYTHONPATH=src .venv/bin/pytest -q
```

---

## Future Scope

### Packaging & Developer Experience
- **Standard Packaging (`pyproject.toml`):** Declare pinned dependencies, editable install support (`pip install -e .`), and a console script entrypoint so `PYTHONPATH=src` is no longer needed.
- **Persistent Checkpointing:** Replace the in-memory `MemorySaver` with a durable LangGraph checkpointer (SQLite/PostgreSQL) so interrupted workflows survive process restarts and support multi-turn human reviews.

### Evaluation & Quality Harness
- **Golden Dataset & Offline Eval Runner:** Add benchmark tasks with reference outputs to measure Supervisor plan validity, Specialist tool accuracy, and end-to-end task completion across model/prompt versions.
- **Reviewer Calibration & Metrics:** Benchmark the Reviewer (LLM-as-Judge) against human-labeled approvals/rejections (precision, recall, F1, calibration error) and track confidence-threshold trade-offs between automated retries and human escalations.
- **CI Regression Gates:** Run deterministic evals and structural assertions automatically on prompt or model updates.

### API, Streaming & UI
- **REST & Streaming Service (FastAPI):** Expose endpoints to submit tasks, stream LangGraph node events (SSE/WebSockets), inspect `ToolInvocationLog` audit trails, and submit human escalation decisions asynchronously.
- **Interactive Trace & Escalation Dashboard:** Build a lightweight UI for reviewing paused subtasks, inspecting specialist tool traces, and approving or overriding outputs.

### Security, Tools & Scalability
- **Containerized Code Sandbox:** Upgrade `code_execution` from an isolated local `python -I` subprocess to an ephemeral Docker/microVM sandbox with strict memory, CPU, and network egress isolation.
- **Asynchronous Execution & Dynamic Tooling:** Convert node/tool handlers to `async` for higher concurrency on I/O-bound tools, and support dynamic tool registration via **MCP (Model Context Protocol)** servers alongside richer research/RAG retrieval tools.
- **Adaptive Re-planning & Cost Budgets:** Allow the Supervisor to dynamically amend an `ExecutionPlan` mid-run when subtasks uncover unexpected blockers, and enforce per-task token/cost budgets in `OrchestratorState`.
