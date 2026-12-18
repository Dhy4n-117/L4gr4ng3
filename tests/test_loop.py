"""Mocked unit and end-to-end tests for Lagrange planner, agy runner, loop, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from typer.testing import CliRunner

import cli as lagrange_cli
from broker.db import Database
from broker.models import (
    DecisionAuthor,
    PlannerAction,
    PlannerOutput,
    TaskStatus,
    WorkReport,
)
from orchestrator.agy_runner import AgyRunResult, ensure_work_report, run_agy
from orchestrator.loop import (
    MAX_ITERATIONS_REASON,
    MCPServerUnreachableError,
    detect_duplicate_blocker,
    extract_error_signature,
    run_task_loop,
    verify_mcp_server_reachable,
)
from orchestrator.planner import (
    GeminiPlanner,
    PlannerError,
    PlannerRateLimitError,
    build_planner_prompt,
)


class _FakeRateLimitError(Exception):
    """Lightweight 429 error double matching google-genai error attributes."""

    def __init__(self, message: str = "429 RESOURCE_EXHAUSTED") -> None:
        super().__init__(message)
        self.code = 429
        self.status = "RESOURCE_EXHAUSTED"


def _make_fake_client(responses: list[Any]) -> MagicMock:
    """Build a mocked google-genai client returning queued responses or raising exceptions."""
    queue = list(responses)

    def _generate_content(**_kwargs: Any) -> Any:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, PlannerOutput):
            return SimpleNamespace(text=item.model_dump_json())
        return SimpleNamespace(text=str(item))

    client = MagicMock()
    client.models.generate_content.side_effect = _generate_content
    return client


# ---------------------------------------------------------------------------
# Planner tests (structured JSON output, compact prompt, 429 backoff)
# ---------------------------------------------------------------------------


def test_planner_returns_structured_output_and_clears_instruction_on_approve(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "planner.db")
    task = db.create_task(
        repo_path=str(tmp_path),
        goal="Add health endpoint",
        constraints=["Keep dependencies minimal"],
        acceptance_criteria=["GET /health returns 200"],
    )

    fake_client = _make_fake_client(
        [
            PlannerOutput(
                action=PlannerAction.APPROVE,
                next_instruction="should be stripped",
                rationale="All tests pass and acceptance criteria are met.",
                new_constraints=[],
            )
        ]
    )
    planner = GeminiPlanner(client=fake_client, model="gemini-3.8-flash")
    result = planner.plan(task=task, recent_decisions=[], latest_report=None)

    assert result.action == PlannerAction.APPROVE
    assert result.next_instruction == ""
    assert "acceptance criteria" in result.rationale

    call_kwargs = fake_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert call_kwargs["config"].response_mime_type == "application/json"


def test_build_planner_prompt_truncates_test_tail_and_caps_decisions(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "prompt.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Compact prompt test")
    for idx in range(1, 9):
        db.log_decision(task.id, DecisionAuthor.PLANNER, f"Decision #{idx}")

    huge_tail = "\n".join(f"pytest-line-{i}" for i in range(1, 80))
    report = WorkReport(
        id=1,
        task_id=task.id,
        iteration=1,
        summary="Updated parser",
        files_changed=["parser.py"],
        git_diff_stat=" parser.py | 4 ++--",
        test_output_tail=huge_tail,
        blockers="",
        created_at="2026-12-18T10:00:00+00:00",
    )

    prompt = build_planner_prompt(
        task=task,
        recent_decisions=db.get_decisions(task.id),
        latest_report=report,
    )
    # Only last 5 decisions included
    assert "Decision #1" not in prompt
    assert "Decision #4" in prompt
    assert "Decision #8" in prompt
    # Only last 30 lines of test output included
    assert "pytest-line-1\n" not in prompt
    assert "pytest-line-50" in prompt
    assert "pytest-line-79" in prompt
    assert "parser.py | 4 ++--" in prompt


def test_planner_retries_429_with_exponential_backoff_and_recovers(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "backoff_ok.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Retry 429 test")
    sleeps: list[float] = []

    fake_client = _make_fake_client(
        [
            _FakeRateLimitError(),
            _FakeRateLimitError(),
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Implement health route and tests.",
                rationale="Recovered after transient rate limits.",
            ),
        ]
    )
    planner = GeminiPlanner(
        client=fake_client,
        max_retries=3,
        base_backoff_seconds=2.0,
        sleep_fn=sleeps.append,
    )
    output = planner.plan(task=task, recent_decisions=[])

    assert output.action == PlannerAction.CONTINUE
    assert sleeps == [2.0, 4.0]
    assert fake_client.models.generate_content.call_count == 3


def test_planner_raises_rate_limit_error_after_max_retries(tmp_path: Path) -> None:
    db = Database(tmp_path / "backoff_fail.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Exhaust 429 test")
    sleeps: list[float] = []

    fake_client = _make_fake_client(
        [
            _FakeRateLimitError(),
            _FakeRateLimitError(),
            _FakeRateLimitError(),
            _FakeRateLimitError(),
        ]
    )
    planner = GeminiPlanner(
        client=fake_client,
        max_retries=3,
        base_backoff_seconds=1.5,
        sleep_fn=sleeps.append,
    )

    with pytest.raises(PlannerRateLimitError, match="429"):
        planner.plan(task=task, recent_decisions=[])

    assert sleeps == [1.5, 3.0, 6.0]
    assert fake_client.models.generate_content.call_count == 4


def test_planner_rejects_invalid_json_payload(tmp_path: Path) -> None:
    db = Database(tmp_path / "bad_json.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Schema check")
    fake_client = _make_fake_client(["{not-valid-json"])
    planner = GeminiPlanner(client=fake_client)

    with pytest.raises(PlannerError, match="schema validation"):
        planner.plan(task=task, recent_decisions=[])


# ---------------------------------------------------------------------------
# Headless agy runner tests (subprocess handling & fallback report safety)
# ---------------------------------------------------------------------------


def test_run_agy_handles_missing_binary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("orchestrator.agy_runner.shutil.which", lambda _name: None)

    def _raise_missing(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("agy not found")

    monkeypatch.setattr("orchestrator.agy_runner.subprocess.run", _raise_missing)

    result = run_agy(repo_path=str(tmp_path), task_id="task-123")
    assert result.success is False
    assert result.error_type == "binary_not_found"
    assert "not found" in result.error_message


def test_run_agy_handles_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("orchestrator.agy_runner.shutil.which", lambda _name: "agy")

    def _raise_timeout(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(
            cmd=["agy"], timeout=5, output="partial out", stderr="timed out"
        )

    monkeypatch.setattr("orchestrator.agy_runner.subprocess.run", _raise_timeout)

    result = run_agy(repo_path=str(tmp_path), task_id="task-123", timeout_seconds=5)
    assert result.success is False
    assert result.error_type == "timeout"
    assert "5s" in result.error_message
    assert result.stdout == "partial out"
    assert result.stderr == "timed out"


def test_run_agy_handles_nonzero_exit_and_separates_streams(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("orchestrator.agy_runner.shutil.which", lambda _name: "agy")

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[0] == "agy"
        assert cmd[1] == "-p"
        assert "--output-format" in cmd and "json" in cmd
        assert kwargs["cwd"] == str(tmp_path)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=2,
            stdout='{"status": "error"}',
            stderr="permission denied for tool",
        )

    monkeypatch.setattr("orchestrator.agy_runner.subprocess.run", _fake_run)

    result = run_agy(repo_path=str(tmp_path), task_id="task-456")
    assert result.success is False
    assert result.error_type == "nonzero_exit"
    assert result.returncode == 2
    assert result.stderr == "permission denied for tool"
    assert result.parsed_json == {"status": "error"}


def test_ensure_work_report_records_fallback_when_agy_forgets_mcp_call(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "fallback.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Fallback test")
    db.update_task_status(task.id, TaskStatus.CODING)
    db.increment_iteration(task.id)

    payload = {
        "summary": "Implemented feature and ran pytest",
        "files_changed": ["src/app.py", "tests/test_app.py"],
        "test_output_tail": "3 passed in 0.12s",
        "blockers": "",
    }
    run_result = AgyRunResult(
        success=True,
        returncode=0,
        stdout=json.dumps(payload),
        stderr="",
        parsed_json=payload,
    )

    report = ensure_work_report(
        db=db,
        task_id=task.id,
        expected_iteration=1,
        run_result=run_result,
    )
    assert report is not None
    assert run_result.fallback_report_recorded is True
    assert "Implemented feature" in report.summary
    assert report.files_changed == ["src/app.py", "tests/test_app.py"]
    assert db.get_task(task.id).status == TaskStatus.REVIEWING

