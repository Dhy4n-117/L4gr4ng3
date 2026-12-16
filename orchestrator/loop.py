"""Continuous state-machine orchestration loop with quota and loop-breaking guardrails."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass

import httpx

from broker.db import Database
from broker.mcp_server import DEFAULT_MCP_HOST, DEFAULT_MCP_PORT, DEFAULT_MCP_PATH
from broker.models import DecisionAuthor, TaskRecord, TaskStatus, WorkReport

logger = logging.getLogger(__name__)

MAX_ITERATIONS_REASON = (
    "Max automated iterations reached - human review required to protect weekly quota."
)


class MCPServerUnreachableError(ConnectionError):
    """Raised when the local Lagrange MCP server cannot be reached before loop start."""

    def __init__(self, host: str, port: int, detail: str = "") -> None:
        self.host = host
        self.port = port
        suffix = f" ({detail})" if detail else ""
        super().__init__(
            f"Local MCP server is not reachable at http://{host}:{port}{DEFAULT_MCP_PATH}{suffix}. "
            "Start it first with: python cli.py server"
        )


@dataclass
class LoopResult:
    """Final state summary returned when `run_task_loop` exits."""

    task: TaskRecord
    pause_reason: str = ""
    summary: str = ""


def resolve_mcp_endpoint(
    host: str | None = None,
    port: int | None = None,
) -> tuple[str, int]:
    """Resolve the local MCP host and port from arguments or environment variables."""
    resolved_host = host or os.getenv("LAGRANGE_MCP_HOST", DEFAULT_MCP_HOST)
    resolved_port = (
        port
        if port is not None
        else int(os.getenv("LAGRANGE_MCP_PORT", str(DEFAULT_MCP_PORT)))
    )
    return resolved_host, resolved_port


def verify_mcp_server_reachable(
    host: str | None = None,
    port: int | None = None,
    timeout_seconds: float = 3.0,
) -> bool:
    """Verify the local Lagrange MCP server is listening on `host:port`.

    Checks GET `/health` first, falling back to probing `/mcp` if `/health` is absent.
    Raises `MCPServerUnreachableError` when the server cannot be reached.
    """
    resolved_host, resolved_port = resolve_mcp_endpoint(host, port)
    base_url = f"http://{resolved_host}:{resolved_port}"

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            health_resp = client.get(f"{base_url}/health")
            if health_resp.status_code == 200:
                return True

            # Any HTTP response on /mcp (including 400/405/406) confirms the MCP server is bound.
            mcp_resp = client.get(f"{base_url}{DEFAULT_MCP_PATH}")
            if mcp_resp.status_code < 500:
                return True
            raise MCPServerUnreachableError(
                resolved_host,
                resolved_port,
                detail=f"unexpected HTTP {mcp_resp.status_code}",
            )
    except MCPServerUnreachableError:
        raise
    except (httpx.HTTPError, OSError) as exc:
        raise MCPServerUnreachableError(
            resolved_host,
            resolved_port,
            detail=str(exc),
        ) from exc


_ERROR_LINE_RE = re.compile(
    r"(FAILED\b|ERROR\b|AssertionError|Exception:|Traceback|ModuleNotFoundError|"
    r"ImportError|SyntaxError|TypeError|ValueError|RuntimeError|AttributeError)",
    re.IGNORECASE,
)


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def extract_error_signature(report: WorkReport) -> str:
    """Compute a normalized error/blocker fingerprint for duplicate-loop detection.

    Prefers explicit `blockers`; falls back to matching error lines from `test_output_tail`.
    Returns an empty string when no blocker or test error is present.
    """
    if report.blockers and report.blockers.strip():
        return f"blocker:{_normalize_text(report.blockers)}"

    if report.test_output_tail and report.test_output_tail.strip():
        error_lines = [
            _normalize_text(line)
            for line in report.test_output_tail.splitlines()
            if _ERROR_LINE_RE.search(line)
        ]
        if error_lines:
            # Keep the last 3 error lines so minor noise above doesn't mask identical failures
            return "test_error:" + " | ".join(error_lines[-3:])

    return ""


def detect_duplicate_blocker(db: Database, task_id: str) -> str | None:
    """Return the repeated signature if two consecutive work reports share the same error.

    Ignores historical duplicates if a human decision was logged after the latest report
    (so resuming with human guidance gets a fresh attempt).
    """
    recent = db.get_recent_work_reports(task_id, limit=2)
    if len(recent) < 2:
        return None

    latest, previous = recent[0], recent[1]
    sig_latest = extract_error_signature(latest)
    sig_previous = extract_error_signature(previous)
    if not sig_latest or sig_latest != sig_previous:
        return None

    # Allow a fresh pass if human feedback was recorded after the latest work report
    decisions = db.get_decisions(task_id)
    for decision in reversed(decisions):
        if (
            decision.author == DecisionAuthor.HUMAN
            and decision.created_at > latest.created_at
        ):
            return None

    return sig_latest


def is_quota_exhausted(task: TaskRecord) -> bool:
    """Return True when the task has reached or exceeded its automated iteration cap."""
    return task.iteration >= task.max_iterations


def pause_for_human(
    db: Database,
    task_id: str,
    reason: str,
    author: DecisionAuthor = DecisionAuthor.PLANNER,
) -> TaskRecord:
    """Transition a task cleanly into PAUSED_FOR_HUMAN and log the pause reason."""
    return db.update_task_status(
        task_id=task_id,
        new_status=TaskStatus.PAUSED_FOR_HUMAN,
        reason=reason,
        author=author,
    )

