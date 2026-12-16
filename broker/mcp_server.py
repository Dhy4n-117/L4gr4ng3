"""Local Streamable-HTTP MCP Server for Lagrange (Single Source of Truth)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse

from broker.db import Database, TaskNotFoundError, get_default_db_path
from broker.models import (
    DecisionAuthor,
    InvalidStateTransitionError,
    TaskStatus,
)

DEFAULT_MCP_HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 8765
DEFAULT_MCP_PATH = "/mcp"


def capture_git_diff_stat(repo_path: str, timeout_seconds: int = 10) -> str:
    """Capture `git diff --stat` from `repo_path` if it is a valid git repository.

    Returns an empty string if `repo_path` is not a git repository or git fails.
    """
    path = Path(repo_path)
    if not path.exists() or not path.is_dir():
        return ""

    try:
        inside = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
            return ""

        # Prefer `git diff --stat HEAD` when HEAD exists so staged + unstaged edits appear;
        # fall back to `git diff --stat` on repos without an initial commit.
        has_head = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        diff_cmd = (
            ["git", "-C", str(path), "diff", "--stat", "HEAD"]
            if has_head.returncode == 0
            else ["git", "-C", str(path), "diff", "--stat"]
        )
        diff_proc = subprocess.run(
            diff_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        if diff_proc.returncode != 0:
            return ""
        return diff_proc.stdout.strip()
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return ""


def create_mcp_server(db: Database | None = None) -> MCPServer:
    """Create and configure the Lagrange MCPServer bound to the given SQLite Database."""
    database = db if db is not None else Database(get_default_db_path())

    server = MCPServer(
        name="lagrange",
        title="Lagrange Context Broker",
        instructions=(
            "Lagrange is the local Single Source of Truth connecting the Gemini Planner "
            "and headless Antigravity coder. Fetch active task context with "
            "get_active_task, record architectural notes with log_decision, and report "
            "coding outcomes via submit_work_report."
        ),
    )

    @server.custom_route("/health", methods=["GET"])
    async def health_check(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "lagrange",
                "db_path": str(database.db_path),
            }
        )

    @server.tool()
    def get_active_task(task_id: str) -> dict[str, Any]:
        """Return compact task state for a task ID.

        Includes goal, constraints, acceptance_criteria, current_instruction,
        status, iteration count, max_iterations, repo_path, and the last 3 decisions.
        """
        try:
            return database.get_active_task_payload(task_id, decisions_limit=3)
        except TaskNotFoundError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool()
    def submit_work_report(
        task_id: str,
        summary: str,
        files_changed: list[str],
        test_output_tail: str = "",
        blockers: str = "",
    ) -> dict[str, Any]:
        """Save the coder's work report, capture git diff --stat, and transition to REVIEWING.

        Automatically truncates test_output_tail to the last 30 lines / 2000 chars and
        captures `git diff --stat` from the task's repo_path when it is a git repo.
        """
        try:
            task = database.get_task(task_id)
            diff_stat = capture_git_diff_stat(task.repo_path)
            report = database.add_work_report(
                task_id=task_id,
                summary=summary,
                files_changed=files_changed,
                git_diff_stat=diff_stat,
                test_output_tail=test_output_tail,
                blockers=blockers,
                transition_to_reviewing=True,
            )
            updated_task = database.get_task(task_id)
        except (TaskNotFoundError, InvalidStateTransitionError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

        return {
            "report_id": report.id,
            "task_id": report.task_id,
            "iteration": report.iteration,
            "status": updated_task.status.value,
            "summary": report.summary,
            "files_changed": report.files_changed,
            "git_diff_stat": report.git_diff_stat,
            "test_output_tail": report.test_output_tail,
            "blockers": report.blockers,
            "created_at": report.created_at,
        }

    @server.tool()
    def log_decision(task_id: str, author: str, note: str) -> dict[str, Any]:
        """Append a compact architectural note or constraint to the task history.

        `author` must be one of: "planner", "coder", or "human".
        """
        try:
            author_enum = DecisionAuthor(author)
            decision = database.log_decision(
                task_id=task_id,
                author=author_enum,
                note=note,
            )
        except (TaskNotFoundError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

        return {
            "id": decision.id,
            "task_id": decision.task_id,
            "author": decision.author.value,
            "note": decision.note,
            "created_at": decision.created_at,
        }

    @server.tool()
    def update_task_status(
        task_id: str,
        status: str,
        reason: str = "",
    ) -> dict[str, Any]:
        """Validate and apply a strict TaskStatus state transition."""
        try:
            target = TaskStatus(status)
            updated = database.update_task_status(
                task_id=task_id,
                new_status=target,
                reason=reason,
            )
        except (TaskNotFoundError, InvalidStateTransitionError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

        return {
            "task_id": updated.id,
            "status": updated.status.value,
            "iteration": updated.iteration,
            "updated_at": updated.updated_at,
            "reason": reason,
        }

    @server.tool()
    def list_tasks(status: str | None = None) -> list[dict[str, Any]]:
        """List recent Lagrange tasks, optionally filtered by TaskStatus."""
        try:
            status_filter = TaskStatus(status) if status else None
            tasks = database.list_tasks(status=status_filter)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        return [
            {
                "task_id": t.id,
                "repo_path": t.repo_path,
                "goal": t.goal,
                "status": t.status.value,
                "iteration": t.iteration,
                "max_iterations": t.max_iterations,
                "updated_at": t.updated_at,
            }
            for t in tasks
        ]

    return server


def run_server(
    host: str | None = None,
    port: int | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Start the local Lagrange MCP server over Streamable HTTP."""
    resolved_host = host or os.getenv("LAGRANGE_MCP_HOST", DEFAULT_MCP_HOST)
    resolved_port = (
        port
        if port is not None
        else int(os.getenv("LAGRANGE_MCP_PORT", str(DEFAULT_MCP_PORT)))
    )
    database = Database(db_path if db_path is not None else get_default_db_path())
    server = create_mcp_server(database)
    server.run(
        transport="streamable-http",
        host=resolved_host,
        port=resolved_port,
        streamable_http_path=DEFAULT_MCP_PATH,
    )


if __name__ == "__main__":
    run_server()
