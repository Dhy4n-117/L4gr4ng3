"""Continuous state-machine orchestration loop with quota and loop-breaking guardrails."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Callable

import httpx

from broker.db import Database
from broker.mcp_server import DEFAULT_MCP_HOST, DEFAULT_MCP_PORT, DEFAULT_MCP_PATH
from broker.models import (
    DecisionAuthor,
    PlannerAction,
    TaskRecord,
    TaskStatus,
    WorkReport,
)
from orchestrator.agy_runner import AgyRunResult, ensure_work_report, run_agy
from orchestrator.planner import GeminiPlanner, PlannerRateLimitError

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


def format_pause_summary(
    db: Database,
    task: TaskRecord,
    reason: str,
) -> str:
    """Render a concise plain-text status summary whenever the loop pauses for human review."""
    latest = db.get_latest_work_report(task.id)
    lines = [
        "=== Lagrange Paused For Human Review ===",
        f"Task ID   : {task.id}",
        f"Status    : {task.status.value}",
        f"Iteration : {task.iteration} / {task.max_iterations}",
        f"Goal      : {task.goal}",
        f"Reason    : {reason}",
    ]
    if latest is not None:
        lines.append(f"Last Report (iter {latest.iteration}): {latest.summary}")
        if latest.blockers:
            lines.append(f"Blockers  : {latest.blockers}")
    lines.append(
        f'Resume    : python cli.py resume {task.id} --feedback "<your guidance>"'
    )
    return "\n".join(lines)


AgyRunnerCallable = Callable[..., AgyRunResult]


def _step_planning(
    db: Database,
    task: TaskRecord,
    planner: GeminiPlanner,
) -> tuple[TaskRecord, str]:
    """Execute one PLANNING step: ask Gemini for the initial coding instruction."""
    decisions = db.get_decisions(task.id, limit=5)
    try:
        plan = planner.plan(task=task, recent_decisions=decisions, latest_report=None)
    except PlannerRateLimitError as exc:
        reason = str(exc)
        return pause_for_human(db, task.id, reason), reason

    if plan.rationale.strip():
        db.log_decision(task.id, DecisionAuthor.PLANNER, plan.rationale.strip())

    if plan.action == PlannerAction.CONTINUE:
        if not plan.next_instruction.strip():
            reason = "Planner returned CONTINUE with an empty coding instruction."
            return pause_for_human(db, task.id, reason), reason
        db.update_task_instruction(
            task.id,
            plan.next_instruction.strip(),
            new_constraints=plan.new_constraints,
        )
        updated = db.update_task_status(task.id, TaskStatus.CODING)
        return updated, ""

    if plan.action == PlannerAction.PAUSE_FOR_HUMAN:
        if plan.new_constraints:
            db.update_task_instruction(
                task.id,
                task.current_instruction,
                new_constraints=plan.new_constraints,
            )
        reason = plan.rationale.strip() or "Planner requested human input before coding."
        return pause_for_human(db, task.id, reason), reason

    reason = (
        "Planner returned APPROVE during PLANNING before any coding verification ran."
    )
    return pause_for_human(db, task.id, reason), reason


def _step_coding(
    db: Database,
    task: TaskRecord,
    runner_fn: AgyRunnerCallable = run_agy,
) -> tuple[TaskRecord, str]:
    """Execute one CODING step: increment iteration, invoke agy, ensure work report."""
    task = db.increment_iteration(task.id)
    run_result = runner_fn(repo_path=task.repo_path, task_id=task.id)

    report = ensure_work_report(
        db=db,
        task_id=task.id,
        expected_iteration=task.iteration,
        run_result=run_result,
    )
    if report is None:
        reason = (
            run_result.error_message
            or "Headless agy run failed without submitting a work report."
        )
        return pause_for_human(db, task.id, reason, author=DecisionAuthor.CODER), reason

    refreshed = db.get_task(task.id)
    if refreshed.status == TaskStatus.CODING:
        refreshed = db.update_task_status(
            task.id,
            TaskStatus.REVIEWING,
            author=DecisionAuthor.CODER,
        )
    return refreshed, ""


def _step_reviewing(
    db: Database,
    task: TaskRecord,
    planner: GeminiPlanner,
) -> tuple[TaskRecord, str]:
    """Execute one REVIEWING step: ask Gemini to review the latest work report."""
    latest_report = db.get_latest_work_report(task.id)
    if latest_report is None:
        reason = "Task entered REVIEWING with no recorded work report."
        return pause_for_human(db, task.id, reason), reason

    decisions = db.get_decisions(task.id, limit=5)
    try:
        plan = planner.plan(
            task=task,
            recent_decisions=decisions,
            latest_report=latest_report,
        )
    except PlannerRateLimitError as exc:
        reason = str(exc)
        return pause_for_human(db, task.id, reason), reason

    if plan.rationale.strip():
        db.log_decision(task.id, DecisionAuthor.PLANNER, plan.rationale.strip())

    if plan.action == PlannerAction.APPROVE:
        if plan.new_constraints:
            db.update_task_instruction(
                task.id,
                task.current_instruction,
                new_constraints=plan.new_constraints,
            )
        updated = db.update_task_status(
            task.id,
            TaskStatus.DONE,
            reason=plan.rationale.strip() or "Approved by Gemini Planner.",
        )
        return updated, ""

    if plan.action == PlannerAction.CONTINUE:
        if not plan.next_instruction.strip():
            reason = "Planner returned CONTINUE with an empty follow-up instruction."
            return pause_for_human(db, task.id, reason), reason
        db.update_task_instruction(
            task.id,
            plan.next_instruction.strip(),
            new_constraints=plan.new_constraints,
        )
        if is_quota_exhausted(task):
            return pause_for_human(db, task.id, MAX_ITERATIONS_REASON), MAX_ITERATIONS_REASON
        updated = db.update_task_status(task.id, TaskStatus.CODING)
        return updated, ""

    if plan.new_constraints:
        db.update_task_instruction(
            task.id,
            task.current_instruction,
            new_constraints=plan.new_constraints,
        )
    reason = plan.rationale.strip() or "Planner paused task for human review."
    return pause_for_human(db, task.id, reason), reason


_STOP_STATUSES: frozenset[TaskStatus] = frozenset(
    {TaskStatus.DONE, TaskStatus.PAUSED_FOR_HUMAN, TaskStatus.FAILED}
)


def run_task_loop(
    task_id: str,
    db: Database | None = None,
    planner: GeminiPlanner | None = None,
    runner_fn: AgyRunnerCallable = run_agy,
    mcp_host: str | None = None,
    mcp_port: int | None = None,
    health_check_fn: Callable[[str | None, int | None], bool] | None = None,
    output_fn: Callable[[str], None] = print,
) -> LoopResult:
    """Run the continuous Lagrange Planner <-> Antigravity state machine for `task_id`.

    Verifies local MCP server reachability first, then advances the task until it
    reaches DONE, PAUSED_FOR_HUMAN, or FAILED while enforcing hard iteration quota
    and duplicate-error loop-breaking guardrails.
    """
    checker = health_check_fn or verify_mcp_server_reachable
    checker(mcp_host, mcp_port)

    database = db if db is not None else Database()
    active_planner = planner

    def _get_planner() -> GeminiPlanner:
        nonlocal active_planner
        if active_planner is None:
            active_planner = GeminiPlanner()
        return active_planner

    task = database.get_task(task_id)
    pause_reason = ""

    while task.status not in _STOP_STATUSES:
        # 1. Hard quota cap before starting another planning/coding round
        if task.status in (TaskStatus.PLANNING, TaskStatus.CODING) and is_quota_exhausted(task):
            pause_reason = MAX_ITERATIONS_REASON
            task = pause_for_human(database, task.id, pause_reason)
            break

        # 2. Duplicate blocker/error detection across consecutive work reports
        dup_signature = detect_duplicate_blocker(database, task.id)
        if dup_signature is not None:
            pause_reason = (
                "Duplicate error signature detected across consecutive work reports "
                f"({dup_signature}) - pausing to prevent an infinite agent loop."
            )
            task = pause_for_human(database, task.id, pause_reason)
            break

        logger.info(
            "Lagrange step: task=%s status=%s iteration=%d/%d",
            task.id,
            task.status.value,
            task.iteration,
            task.max_iterations,
        )

        if task.status == TaskStatus.PLANNING:
            task, pause_reason = _step_planning(database, task, _get_planner())
        elif task.status == TaskStatus.CODING:
            task, pause_reason = _step_coding(database, task, runner_fn=runner_fn)
        elif task.status == TaskStatus.REVIEWING:
            task, pause_reason = _step_reviewing(database, task, _get_planner())
        else:
            break

    if task.status == TaskStatus.PAUSED_FOR_HUMAN:
        resolved_reason = pause_reason or "Task is paused for human review."
        summary = format_pause_summary(database, task, resolved_reason)
        output_fn(summary)
        return LoopResult(task=task, pause_reason=resolved_reason, summary=summary)

    if task.status == TaskStatus.DONE:
        summary = f"Task {task.id} completed cleanly in {task.iteration} iteration(s)."
        output_fn(summary)
        return LoopResult(task=task, summary=summary)

    summary = f"Task {task.id} ended in state {task.status.value}."
    output_fn(summary)
    return LoopResult(task=task, pause_reason=pause_reason, summary=summary)



