from __future__ import annotations

import argparse
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from orchestrator.agents.specialists import SpecialistOutput
from orchestrator.graph import build_graph
from orchestrator.observability import flush_langfuse, get_langfuse_callback
from orchestrator.state import (
    ExecutionPlan,
    ReviewResult,
    SpecialistType,
    Subtask,
)
from orchestrator.tools import build_default_registry

console = Console()


# ---------------------------------------------------------------------------
# Offline Demo LLM Stubs (for learning/testing without spending API quota)
# ---------------------------------------------------------------------------

class _DemoStructured:
    def __init__(self, fn) -> None:
        self._fn = fn

    def invoke(self, messages: list) -> Any:
        return self._fn(messages)


class _DemoSupervisorLLM:
    def __init__(self, plan: ExecutionPlan) -> None:
        self._plan = plan

    def with_structured_output(self, _schema: Any) -> _DemoStructured:
        return _DemoStructured(lambda _m: self._plan)

    def invoke(self, messages: list) -> AIMessage:
        return AIMessage(
            content=(
                "Phase 1 Demo Report:\n"
                "- Queried live SQLite `metrics` table via ToolRegistry.\n"
                "- Computed average latency and saved `demo_report.md` inside `./sandbox`."
            )
        )


class _DemoSpecialistLLM:
    def bind_tools(self, _tools: list) -> "_DemoSpecialistLLM":
        return self

    def invoke(self, messages: list) -> AIMessage:
        text = "\n".join(str(m.content) for m in messages)
        has_tool = any(m.type == "tool" for m in messages)
        if "Your subtask (t1):" in text and not has_tool:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "demo_db",
                        "name": "database_query",
                        "args": {"query": "SELECT category, value, recorded_at FROM metrics"},
                    }
                ],
            )
        if "Your subtask (t3):" in text and not has_tool:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "demo_write",
                        "name": "file_write",
                        "args": {
                            "path": "demo_report.md",
                            "content": "# Metrics Summary\n- Latency improved from 120.5ms to 98.2ms.\n",
                        },
                    }
                ],
            )
        return AIMessage(content="Subtask completed.")

    def with_structured_output(self, _schema: Any) -> _DemoStructured:
        def _final(messages: list) -> SpecialistOutput:
            text = "\n".join(str(m.content) for m in messages)
            if "Your subtask (t1):" in text:
                return SpecialistOutput(
                    summary="Queried 4 metric rows from SQLite.",
                    details="latency_ms: 120.5 -> 98.2; accuracy: 0.91 -> 0.94",
                    confidence=0.93,
                )
            if "Your subtask (t2):" in text:
                return SpecialistOutput(
                    summary="Checked reference architecture notes.",
                    details="Supervisor -> Specialists -> Reviewer pattern verified.",
                    confidence=0.89,
                )
            return SpecialistOutput(
                summary="Wrote sandbox/demo_report.md.",
                details="Saved markdown metrics summary.",
                confidence=0.91,
            )

        return _DemoStructured(_final)


class _DemoReviewerLLM:
    def __init__(self, low_confidence: bool = False) -> None:
        self._low_confidence = low_confidence
        self._seen_counts: dict[str, int] = {}

    def with_structured_output(self, _schema: Any) -> _DemoStructured:
        def _review(messages: list) -> ReviewResult:
            text = str(messages[-1].content)
            sid = "t1"
            for line in text.splitlines():
                if line.startswith("Subtask ID: "):
                    sid = line.removeprefix("Subtask ID: ").strip()
                    break
            self._seen_counts[sid] = self._seen_counts.get(sid, 0) + 1
            is_first_escalated_pass = self._low_confidence and sid == "t1" and self._seen_counts[sid] == 1
            conf = 0.42 if is_first_escalated_pass else 0.92
            return ReviewResult(
                subtask_id=sid,
                approved=True,
                confidence=conf,
                feedback="Low confidence — operator review requested." if conf < 0.6 else "Verified.",
                issues=[],
            )

        return _DemoStructured(_review)


def _build_demo_app(registry, escalate: bool):
    plan = ExecutionPlan(
        goal_summary="Query metrics & gather context in parallel, then write report",
        subtasks=[
            Subtask(
                id="t1",
                description="Query metrics table from SQLite",
                assigned_specialist=SpecialistType.DATA_ANALYSIS,
                dependencies=[],
                required_input=["metrics table"],
                expected_output_format=["table rows"],
                estimated_complexity="low",
            ),
            Subtask(
                id="t2",
                description="Gather architecture context",
                assigned_specialist=SpecialistType.RESEARCH,
                dependencies=[],
                required_input=["architecture overview"],
                expected_output_format=["bullet summary"],
                estimated_complexity="low",
            ),
            Subtask(
                id="t3",
                description="Write summary markdown file to sandbox",
                assigned_specialist=SpecialistType.WRITING,
                dependencies=["t1", "t2"],
                required_input=["t1 rows", "t2 summary"],
                expected_output_format=["markdown file"],
                estimated_complexity="medium",
            ),
        ],
    )
    return build_graph(
        registry=registry,
        supervisor_llm=_DemoSupervisorLLM(plan),  # type: ignore[arg-type]
        specialist_llm=_DemoSpecialistLLM(),  # type: ignore[arg-type]
        reviewer_llm=_DemoReviewerLLM(low_confidence=escalate),  # type: ignore[arg-type]
    )


def _render_summary(result: dict[str, Any], registry) -> None:
    plan: ExecutionPlan | None = result.get("plan")
    if plan:
        plan_table = Table(title=f"Execution Plan: {plan.goal_summary}")
        plan_table.add_column("ID", style="cyan")
        plan_table.add_column("Specialist", style="magenta")
        plan_table.add_column("Dependencies")
        plan_table.add_column("Description")
        for s in plan.subtasks:
            plan_table.add_row(
                s.id,
                s.assigned_specialist.value,
                ", ".join(s.dependencies) or "-",
                s.description,
            )
        console.print(plan_table)

    console.print(Panel(result.get("final_output") or "(no final output)", title="Final Output", border_style="green"))

    trace_table = Table(title="LangGraph Execution Trace")
    trace_table.add_column("#", style="dim")
    trace_table.add_column("Node", style="cyan")
    trace_table.add_column("Details")
    for idx, entry in enumerate(result.get("execution_trace", []), start=1):
        node_name = str(entry.get("node", ""))
        details = {k: v for k, v in entry.items() if k != "node"}
        trace_table.add_row(str(idx), node_name, str(details))
    console.print(trace_table)

    logs = registry.get_logs()
    if logs:
        log_table = Table(title="ToolRegistry Audit Log")
        log_table.add_column("Tool", style="yellow")
        log_table.add_column("Agent")
        log_table.add_column("Success")
        log_table.add_column("Latency (ms)", justify="right")
        for log in logs:
            log_table.add_row(
                log.tool_name,
                log.agent_name,
                "[green]True[/green]" if log.success else f"[red]False ({log.error})[/red]",
                f"{log.latency_ms:.2f}",
            )
        console.print(log_table)


def _render_escalation_prompt(payload: dict[str, Any]) -> None:
    console.print(
        Panel(
            f"[bold yellow]Human Escalation Required[/bold yellow]\n"
            f"[bold]Reason:[/bold] {payload.get('reason')}\n"
            f"[bold]Recommended Action:[/bold] [cyan]{payload.get('recommended_action')}[/cyan]\n"
            f"[bold]Why:[/bold] {payload.get('recommendation_reason')}",
            border_style="yellow",
        )
    )

    subtasks = payload.get("subtasks", [])
    if subtasks:
        esc_table = Table(title="Subtask Details for Operator Review")
        esc_table.add_column("ID", style="cyan")
        esc_table.add_column("Status")
        esc_table.add_column("Spec / Rev Conf")
        esc_table.add_column("Output Summary")
        esc_table.add_column("Review Feedback / Error")
        for item in subtasks:
            flag = " [red]*[/red]" if item.get("flagged") else ""
            out = item.get("output") or {}
            summary = out.get("summary") or str(out)[:80]
            feedback = item.get("error") or item.get("reviewer_feedback") or "-"
            esc_table.add_row(
                f"{item['subtask_id']}{flag}",
                item["status"],
                f"{item['specialist_confidence']:.2f} / {item['reviewer_confidence']:.2f}",
                summary,
                feedback,
            )
        console.print(esc_table)

    options = payload.get("options", {})
    if options:
        opts_lines = "\n".join(f"• [bold]{k}[/bold]: {v}" for k, v in options.items())
        console.print(Panel(opts_lines, title="Valid Decisions", border_style="dim"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 1 Multi-Agent Orchestrator.")
    parser.add_argument("request", nargs="?", default="Analyze the sample metrics database and write a summary report.")
    parser.add_argument("--demo", action="store_true", help="Run offline demo with scripted LLMs and real tools.")
    parser.add_argument("--escalate", action="store_true", help="In --demo mode, trigger human-in-the-loop escalation.")
    parser.add_argument("--auto-approve", action="store_true", help="Auto-resume human escalation prompts (for scripts).")
    args = parser.parse_args()

    registry = build_default_registry()
    app = _build_demo_app(registry, escalate=args.escalate) if args.demo else build_graph(registry=registry)

    thread_id = f"run-{uuid4().hex[:8]}"
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

    langfuse_handler = None if args.demo else get_langfuse_callback()
    if langfuse_handler is not None:
        config["callbacks"] = [langfuse_handler]

    trace_status = "Enabled (Langfuse)" if langfuse_handler is not None else "Local only"
    console.print(
        Panel(
            f"[bold]Task:[/bold] {args.request}\n"
            f"[bold]Thread:[/bold] {thread_id}\n"
            f"[bold]Tracing:[/bold] {trace_status}",
            title="Phase 1 Orchestrator",
        )
    )

    try:
        result = app.invoke({"user_request": args.request}, config=config)

        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            _render_escalation_prompt(payload)
            if args.auto_approve:
                decision = {"action": "approve", "note": "Approved automatically via --auto-approve."}
            else:
                decision = console.input(
                    "[bold yellow]Decision (approve | retry: <feedback> | reject: <reason>):[/bold yellow] "
                )
            result = app.invoke(Command(resume=decision), config=config)

        _render_summary(result, registry)
    finally:
        if langfuse_handler is not None:
            flush_langfuse()


if __name__ == "__main__":
    main()
