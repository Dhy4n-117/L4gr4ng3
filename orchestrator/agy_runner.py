"""Headless Antigravity CLI (`agy`) subprocess wrapper with fallback report safety."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from broker.db import Database
from broker.mcp_server import capture_git_diff_stat
from broker.models import WorkReport, truncate_test_output

DEFAULT_AGY_TIMEOUT = 300
DEFAULT_MCP_SERVER_NAME = "lagrange"


@dataclass
class AgyRunResult:
    """Structured outcome from a single headless `agy -p` invocation."""

    success: bool
    returncode: int | None
    stdout: str
    stderr: str
    parsed_json: dict[str, Any] | list[Any] | None = None
    error_type: str | None = None  # "binary_not_found" | "timeout" | "nonzero_exit"
    error_message: str = ""
    fallback_report_recorded: bool = False


def build_agy_prompt(
    task_id: str,
    mcp_server_name: str = DEFAULT_MCP_SERVER_NAME,
) -> str:
    """Construct a compact, deterministic headless prompt for Antigravity (`agy -p`)."""
    return (
        f"You are the headless coding agent working under the Lagrange orchestrator.\n"
        f"1. Call the `{mcp_server_name}` MCP tool `get_active_task(task_id=\"{task_id}\")` "
        f"to read the goal, constraints, acceptance criteria, current_instruction, and recent decisions.\n"
        f"2. Execute `current_instruction` directly in this repository and run the relevant tests.\n"
        f"3. Call the `{mcp_server_name}` MCP tool `submit_work_report(task_id=\"{task_id}\", "
        f"summary=..., files_changed=[...], test_output_tail=..., blockers=...)` with a concise summary, "
        f"changed file paths, at most the last 30 lines of test output, and any blockers.\n"
        f"Keep responses concise and do not skip `submit_work_report`."
    )


def _try_parse_json(raw: str) -> dict[str, Any] | list[Any] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped)
        if isinstance(data, (dict, list)):
            return data
    except json.JSONDecodeError:
        pass

    # Fallback: attempt parsing the last JSON object line if stdout had leading logs
    for line in reversed(stripped.splitlines()):
        candidate = line.strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    return None


def _extract_fallback_fields(
    parsed_json: dict[str, Any] | list[Any] | None,
    stdout: str,
    stderr: str,
) -> tuple[str, list[str], str, str]:
    """Extract (summary, files_changed, test_output_tail, blockers) from agy stdout JSON."""
    summary = ""
    files_changed: list[str] = []
    test_output_tail = ""
    blockers = ""

    if isinstance(parsed_json, dict):
        for key in ("summary", "result", "response", "output", "text", "message"):
            val = parsed_json.get(key)
            if isinstance(val, str) and val.strip():
                summary = val.strip()
                break
        raw_files = parsed_json.get("files_changed")
        if isinstance(raw_files, list):
            files_changed = [str(f) for f in raw_files if str(f).strip()]
        raw_tail = parsed_json.get("test_output_tail")
        if isinstance(raw_tail, str):
            test_output_tail = raw_tail
        raw_blockers = parsed_json.get("blockers") or parsed_json.get("error")
        if isinstance(raw_blockers, str):
            blockers = raw_blockers.strip()
    elif isinstance(parsed_json, list) and parsed_json:
        summary = json.dumps(parsed_json[-1])[:1000]

    if not summary:
        fallback_text = stdout.strip() or stderr.strip()
        summary = (
            fallback_text[:1000]
            if fallback_text
            else "Headless agy run exited cleanly without calling submit_work_report."
        )

    return (
        f"[Fallback report from agy stdout] {summary}",
        files_changed,
        truncate_test_output(test_output_tail),
        blockers,
    )


def run_agy(
    repo_path: str,
    task_id: str,
    timeout_seconds: int | None = None,
    agy_executable: str = "agy",
    mcp_server_name: str = DEFAULT_MCP_SERVER_NAME,
) -> AgyRunResult:
    """Invoke headless `agy -p <prompt> --output-format json` in `repo_path`."""
    timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else int(os.getenv("LAGRANGE_AGY_TIMEOUT", str(DEFAULT_AGY_TIMEOUT)))
    )
    prompt = build_agy_prompt(task_id=task_id, mcp_server_name=mcp_server_name)
    resolved_bin = shutil.which(agy_executable) or agy_executable
    cmd = [resolved_bin, "-p", prompt, "--output-format", "json"]

    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return AgyRunResult(
            success=False,
            returncode=None,
            stdout="",
            stderr="",
            error_type="binary_not_found",
            error_message=(
                f"Antigravity CLI binary `{agy_executable}` was not found on PATH."
            ),
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return AgyRunResult(
            success=False,
            returncode=None,
            stdout=out,
            stderr=err,
            error_type="timeout",
            error_message=f"Headless `agy` timed out after {timeout}s.",
        )

    parsed = _try_parse_json(proc.stdout)
    if proc.returncode != 0:
        return AgyRunResult(
            success=False,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            parsed_json=parsed,
            error_type="nonzero_exit",
            error_message=(
                f"Headless `agy` exited with code {proc.returncode}: "
                f"{(proc.stderr or proc.stdout).strip()[:400]}"
            ),
        )

    return AgyRunResult(
        success=True,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        parsed_json=parsed,
    )


def ensure_work_report(
    db: Database,
    task_id: str,
    expected_iteration: int,
    run_result: AgyRunResult,
) -> WorkReport | None:
    """Verify a work report exists for `expected_iteration`; record a fallback if `agy` forgot.

    Returns the WorkReport for the iteration if present or created, else None.
    """
    latest = db.get_latest_work_report(task_id)
    if latest is not None and latest.iteration == expected_iteration:
        return latest

    if not run_result.success:
        return None

    task = db.get_task(task_id)
    summary, files_changed, test_output_tail, blockers = _extract_fallback_fields(
        parsed_json=run_result.parsed_json,
        stdout=run_result.stdout,
        stderr=run_result.stderr,
    )
    diff_stat = capture_git_diff_stat(task.repo_path)
    report = db.add_work_report(
        task_id=task_id,
        summary=summary,
        files_changed=files_changed,
        git_diff_stat=diff_stat,
        test_output_tail=test_output_tail,
        blockers=blockers,
        iteration=expected_iteration,
        transition_to_reviewing=True,
    )
    run_result.fallback_report_recorded = True
    return report
