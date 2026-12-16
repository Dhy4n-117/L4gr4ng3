"""Command-line interface for Lagrange (Local MCP Broker & Gemini-Antigravity Loop)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv

from broker.db import Database, TaskNotFoundError, get_default_db_path
from broker.mcp_server import DEFAULT_MCP_HOST, DEFAULT_MCP_PORT, DEFAULT_MCP_PATH, run_server
from broker.models import DecisionAuthor, InvalidStateTransitionError, TaskStatus
from orchestrator.loop import (
    MCPServerUnreachableError,
    resolve_mcp_endpoint,
    run_task_loop,
)
from orchestrator.planner import PlannerError

load_dotenv()

app = typer.Typer(
    name="lagrange",
    help="Lagrange - Local MCP Context Broker and Gemini-Antigravity Coding Loop.",
    no_args_is_help=True,
    add_completion=False,
)


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _open_db(db_path: Optional[Path]) -> Database:
    resolved = str(db_path) if db_path is not None else get_default_db_path()
    return Database(resolved)


@app.command()
def server(
    host: Optional[str] = typer.Option(
        None,
        "--host",
        help=f"Bind address for the Streamable HTTP MCP server (default: {DEFAULT_MCP_HOST}).",
    ),
    port: Optional[int] = typer.Option(
        None,
        "--port",
        help=f"Port for the Streamable HTTP MCP server (default: {DEFAULT_MCP_PORT}).",
    ),
    db: Optional[Path] = typer.Option(
        None,
        "--db",
        help="Path to the SQLite database file (defaults to LAGRANGE_DB_PATH or lagrange.db).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Start the local Streamable HTTP MCP broker server."""
    _configure_logging(verbose)
    resolved_host, resolved_port = resolve_mcp_endpoint(host, port)
    db_file = str(db) if db is not None else get_default_db_path()
    typer.echo(
        f"Starting Lagrange MCP server on http://{resolved_host}:{resolved_port}{DEFAULT_MCP_PATH} "
        f"(db: {db_file})"
    )
    run_server(host=resolved_host, port=resolved_port, db_path=db_file)


@app.command()
def start(
    repo: Path = typer.Option(
        ...,
        "--repo",
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
        help="Target repository directory for headless Antigravity execution.",
    ),
    goal: str = typer.Option(
        ...,
        "--goal",
        help="High-level engineering goal for the Planner -> Coder loop.",
    ),
    max_iter: int = typer.Option(
        3,
        "--max-iter",
        min=1,
        help="Hard automated iteration cap before pausing for human review.",
    ),
    constraint: Optional[list[str]] = typer.Option(
        None,
        "--constraint",
        help="Optional constraint to enforce (repeatable).",
    ),
    criteria: Optional[list[str]] = typer.Option(
        None,
        "--criteria",
        help="Optional acceptance criterion (repeatable).",
    ),
    host: Optional[str] = typer.Option(None, "--host", help="Local MCP server host."),
    port: Optional[int] = typer.Option(None, "--port", help="Local MCP server port."),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite database file."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Create a new task and run the continuous Gemini <-> Antigravity loop."""
    _configure_logging(verbose)
    database = _open_db(db)
    task = database.create_task(
        repo_path=str(repo),
        goal=goal,
        constraints=constraint or [],
        acceptance_criteria=criteria or [],
        max_iterations=max_iter,
    )
    typer.echo(f"Created task {task.id} (repo: {task.repo_path}, max_iter: {task.max_iterations})")

    try:
        result = run_task_loop(
            task_id=task.id,
            db=database,
            mcp_host=host,
            mcp_port=port,
            output_fn=typer.echo,
        )
    except (MCPServerUnreachableError, PlannerError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if result.task.status == TaskStatus.FAILED:
        raise typer.Exit(code=1)


@app.command()
def status(
    task_id: Optional[str] = typer.Argument(
        None,
        help="Task UUID to inspect. Omit to list recent tasks.",
    ),
    filter_status: Optional[str] = typer.Option(
        None,
        "--status",
        help="Filter listed tasks by status (only used when task_id is omitted).",
    ),
    limit: int = typer.Option(
        10,
        "--limit",
        min=1,
        help="Maximum number of recent tasks to display when task_id is omitted.",
    ),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite database file."),
) -> None:
    """Display task state, iteration count, and latest work report."""
    database = _open_db(db)

    if task_id is None:
        try:
            status_enum = TaskStatus(filter_status) if filter_status else None
        except ValueError as exc:
            typer.echo(f"Invalid status filter '{filter_status}': {exc}", err=True)
            raise typer.Exit(code=1) from exc

        tasks = database.list_tasks(status=status_enum, limit=limit)
        if not tasks:
            typer.echo("No tasks found.")
            return

        typer.echo(f"{'TASK ID':<38} {'STATUS':<18} {'ITER':<7} GOAL")
        typer.echo("-" * 92)
        for item in tasks:
            iter_col = f"{item.iteration}/{item.max_iterations}"
            goal_preview = item.goal if len(item.goal) <= 48 else item.goal[:45] + "..."
            typer.echo(f"{item.id:<38} {item.status.value:<18} {iter_col:<7} {goal_preview}")
        return

    try:
        task = database.get_task(task_id)
    except TaskNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    decisions = database.get_decisions(task.id, limit=5)
    latest_report = database.get_latest_work_report(task.id)

    typer.echo(f"Task ID    : {task.id}")
    typer.echo(f"Status     : {task.status.value}")
    typer.echo(f"Iteration  : {task.iteration} / {task.max_iterations}")
    typer.echo(f"Repo Path  : {task.repo_path}")
    typer.echo(f"Goal       : {task.goal}")
    typer.echo(f"Updated At : {task.updated_at}")

    if task.constraints:
        typer.echo("Constraints:")
        for item in task.constraints:
            typer.echo(f"  - {item}")

    if task.acceptance_criteria:
        typer.echo("Acceptance Criteria:")
        for item in task.acceptance_criteria:
            typer.echo(f"  - {item}")

    if task.current_instruction:
        typer.echo(f"Current Instruction:\n  {task.current_instruction}")

    if decisions:
        typer.echo("Recent Decisions:")
        for decision in decisions:
            typer.echo(f"  - [{decision.author.value}] {decision.note}")

    if latest_report is not None:
        typer.echo("")
        typer.echo(f"Latest Work Report (iteration {latest_report.iteration}):")
        typer.echo(f"  Summary : {latest_report.summary}")
        files = ", ".join(latest_report.files_changed) if latest_report.files_changed else "(none)"
        typer.echo(f"  Files   : {files}")
        if latest_report.git_diff_stat:
            typer.echo("  Git Diff Stat:")
            for line in latest_report.git_diff_stat.splitlines():
                typer.echo(f"    {line}")
        if latest_report.blockers:
            typer.echo(f"  Blockers: {latest_report.blockers}")
        if latest_report.test_output_tail:
            typer.echo("  Test Output Tail:")
            for line in latest_report.test_output_tail.splitlines():
                typer.echo(f"    {line}")
    else:
        typer.echo("Latest Work Report: (none yet)")


@app.command()
def resume(
    task_id: str = typer.Argument(..., help="UUID of a paused task to resume."),
    feedback: str = typer.Option(
        ...,
        "--feedback",
        help="Human guidance injected as a decision before re-entering PLANNING.",
    ),
    extra_iter: int = typer.Option(
        0,
        "--extra-iter",
        min=0,
        help=(
            "Additional iterations to add to max_iterations "
            "(defaults to +1 automatically if the task paused at its iteration cap)."
        ),
    ),
    host: Optional[str] = typer.Option(None, "--host", help="Local MCP server host."),
    port: Optional[int] = typer.Option(None, "--port", help="Local MCP server port."),
    db: Optional[Path] = typer.Option(None, "--db", help="Path to SQLite database file."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Inject human feedback as a decision, reset status to PLANNING, and resume the loop."""
    _configure_logging(verbose)
    database = _open_db(db)

    try:
        task = database.get_task(task_id)
    except TaskNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if task.status != TaskStatus.PAUSED_FOR_HUMAN:
        typer.echo(
            f"Error: Task {task.id} is in state {task.status.value}; "
            "only PAUSED_FOR_HUMAN tasks can be resumed.",
            err=True,
        )
        raise typer.Exit(code=1)

    if not feedback.strip():
        typer.echo("Error: --feedback cannot be empty.", err=True)
        raise typer.Exit(code=1)

    database.log_decision(task.id, DecisionAuthor.HUMAN, feedback.strip())

    grant = extra_iter if extra_iter > 0 else (1 if task.iteration >= task.max_iterations else 0)
    if grant > 0:
        task = database.extend_max_iterations(task.id, additional=grant)
        typer.echo(
            f"Extended max_iterations for task {task.id} to {task.max_iterations}."
        )

    try:
        database.update_task_status(
            task.id,
            TaskStatus.PLANNING,
            reason="Resumed by human with guidance.",
            author=DecisionAuthor.HUMAN,
        )
    except InvalidStateTransitionError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Resuming task {task.id} in PLANNING...")
    try:
        result = run_task_loop(
            task_id=task.id,
            db=database,
            mcp_host=host,
            mcp_port=port,
            output_fn=typer.echo,
        )
    except (MCPServerUnreachableError, PlannerError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if result.task.status == TaskStatus.FAILED:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
