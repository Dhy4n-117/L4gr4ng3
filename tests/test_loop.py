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


# ---------------------------------------------------------------------------
# MCP reachability and end-to-end orchestration loop tests
# ---------------------------------------------------------------------------


def test_verify_mcp_server_reachable_probes_health_and_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeClient:
        def __init__(self, responses: dict[str, Any]) -> None:
            self._responses = responses

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def get(self, url: str) -> Any:
            target = self._responses[url]
            if isinstance(target, Exception):
                raise target
            return SimpleNamespace(status_code=target)

    # 1. /health returns 200
    monkeypatch.setattr(
        "orchestrator.loop.httpx.Client",
        lambda **_kw: _FakeClient({"http://127.0.0.1:8765/health": 200}),
    )
    assert verify_mcp_server_reachable("127.0.0.1", 8765) is True

    # 2. /health 404, /mcp returns 405 -> server is bound and reachable
    monkeypatch.setattr(
        "orchestrator.loop.httpx.Client",
        lambda **_kw: _FakeClient(
            {
                "http://127.0.0.1:8765/health": 404,
                "http://127.0.0.1:8765/mcp": 405,
            }
        ),
    )
    assert verify_mcp_server_reachable("127.0.0.1", 8765) is True

    # 3. Connection error raises MCPServerUnreachableError
    monkeypatch.setattr(
        "orchestrator.loop.httpx.Client",
        lambda **_kw: _FakeClient(
            {"http://127.0.0.1:8765/health": httpx.ConnectError("connection refused")}
        ),
    )
    with pytest.raises(MCPServerUnreachableError, match="127.0.0.1:8765"):
        verify_mcp_server_reachable("127.0.0.1", 8765)


def test_loop_end_to_end_happy_path_multi_iteration(tmp_path: Path) -> None:
    db = Database(tmp_path / "e2e.db")
    task = db.create_task(
        repo_path=str(tmp_path),
        goal="Build math utility with unit tests",
        max_iterations=3,
    )

    fake_client = _make_fake_client(
        [
            # Initial PLANNING
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Create math_utils.py with add() and tests.",
                rationale="Start with core function and baseline tests.",
                new_constraints=["Type-annotate all public functions"],
            ),
            # REVIEWING iter 1 -> request one more refinement
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Add zero-division test case to test_math_utils.py.",
                rationale="Core tests pass; edge-case coverage is missing.",
                new_constraints=["Avoid external dependencies"],
            ),
            # REVIEWING iter 2 -> APPROVE
            PlannerOutput(
                action=PlannerAction.APPROVE,
                next_instruction="",
                rationale="All acceptance criteria and edge-case tests pass.",
            ),
        ]
    )
    planner = GeminiPlanner(client=fake_client)
    coder_calls: list[int] = []

    def _mock_agy(repo_path: str, task_id: str) -> AgyRunResult:
        current = db.get_task(task_id)
        coder_calls.append(current.iteration)
        db.add_work_report(
            task_id=task_id,
            summary=f"Completed coding pass {current.iteration}",
            files_changed=["math_utils.py", "tests/test_math_utils.py"],
            git_diff_stat=" math_utils.py | 10 ++++++++++",
            test_output_tail=f"iter {current.iteration}: 2 passed",
            blockers="",
            transition_to_reviewing=True,
        )
        return AgyRunResult(success=True, returncode=0, stdout='{"ok": true}', stderr="")

    output_lines: list[str] = []
    result = run_task_loop(
        task_id=task.id,
        db=db,
        planner=planner,
        runner_fn=_mock_agy,
        health_check_fn=lambda _h, _p: True,
        output_fn=output_lines.append,
    )

    assert result.task.status == TaskStatus.DONE
    assert result.task.iteration == 2
    assert coder_calls == [1, 2]
    assert result.task.constraints == [
        "Type-annotate all public functions",
        "Avoid external dependencies",
    ]
    assert len(db.get_work_reports(task.id)) == 2
    assert any("completed cleanly" in line for line in output_lines)


def test_loop_enforces_hard_quota_cap_and_allows_final_iter_approval(
    tmp_path: Path,
) -> None:
    # Case A: max_iterations=2, Gemini keeps asking CONTINUE -> pauses after iter 2
    db = Database(tmp_path / "quota.db")
    task = db.create_task(
        repo_path=str(tmp_path),
        goal="Iterative task hitting quota cap",
        max_iterations=2,
    )
    fake_client = _make_fake_client(
        [
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Step 1",
                rationale="First pass.",
            ),
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Step 2",
                rationale="Second pass.",
            ),
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Step 3 (should not execute automatically)",
                rationale="Still needs one more pass.",
            ),
        ]
    )
    planner = GeminiPlanner(client=fake_client)
    coder_runs = 0

    def _mock_agy(repo_path: str, task_id: str) -> AgyRunResult:
        nonlocal coder_runs
        coder_runs += 1
        db.add_work_report(
            task_id=task_id,
            summary=f"Pass {coder_runs}",
            files_changed=["app.py"],
            test_output_tail=f"1 failed in pass {coder_runs}",
            blockers=f"Distinct issue #{coder_runs}",
            transition_to_reviewing=True,
        )
        return AgyRunResult(success=True, returncode=0, stdout="{}", stderr="")

    captured: list[str] = []
    result = run_task_loop(
        task_id=task.id,
        db=db,
        planner=planner,
        runner_fn=_mock_agy,
        health_check_fn=lambda _h, _p: True,
        output_fn=captured.append,
    )

    assert result.task.status == TaskStatus.PAUSED_FOR_HUMAN
    assert result.task.iteration == 2
    assert coder_runs == 2
    assert result.pause_reason == MAX_ITERATIONS_REASON
    assert any(MAX_ITERATIONS_REASON in line for line in captured)

    # Case B: max_iterations=1 can still reach DONE when Gemini approves iteration 1
    task_single = db.create_task(
        repo_path=str(tmp_path),
        goal="Single-shot task",
        max_iterations=1,
    )
    planner_single = GeminiPlanner(
        client=_make_fake_client(
            [
                PlannerOutput(
                    action=PlannerAction.CONTINUE,
                    next_instruction="Fix typo",
                    rationale="Single quick edit.",
                ),
                PlannerOutput(
                    action=PlannerAction.APPROVE,
                    next_instruction="",
                    rationale="Verified clean.",
                ),
            ]
        )
    )
    result_single = run_task_loop(
        task_id=task_single.id,
        db=db,
        planner=planner_single,
        runner_fn=_mock_agy,
        health_check_fn=lambda _h, _p: True,
        output_fn=lambda _s: None,
    )
    assert result_single.task.status == TaskStatus.DONE
    assert result_single.task.iteration == 1


def test_loop_breaks_immediately_on_duplicate_blocker(tmp_path: Path) -> None:
    db = Database(tmp_path / "dup.db")
    task = db.create_task(
        repo_path=str(tmp_path),
        goal="Fix broken DB migration",
        max_iterations=5,
    )

    fake_client = _make_fake_client(
        [
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Run migration script.",
                rationale="Attempt migration.",
            ),
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Retry migration with fallback flag.",
                rationale="Try alternate flag.",
            ),
            # Should never be called because duplicate blocker triggers before REVIEWING iter 2
            PlannerOutput(
                action=PlannerAction.CONTINUE,
                next_instruction="Should not be reached",
                rationale="Should not be reached",
            ),
        ]
    )
    planner = GeminiPlanner(client=fake_client)
    runs = 0

    def _mock_agy_same_blocker(repo_path: str, task_id: str) -> AgyRunResult:
        nonlocal runs
        runs += 1
        db.add_work_report(
            task_id=task_id,
            summary=f"Attempt {runs} failed",
            files_changed=["migrations.py"],
            blockers="PermissionError:   /etc/protected.conf denied",
            transition_to_reviewing=True,
        )
        return AgyRunResult(success=True, returncode=0, stdout="{}", stderr="")

    result = run_task_loop(
        task_id=task.id,
        db=db,
        planner=planner,
        runner_fn=_mock_agy_same_blocker,
        health_check_fn=lambda _h, _p: True,
        output_fn=lambda _s: None,
    )

    assert result.task.status == TaskStatus.PAUSED_FOR_HUMAN
    assert runs == 2
    assert "Duplicate error signature" in result.pause_reason
    # Planner was only called twice (initial PLANNING + REVIEWING iter 1), not after duplicate
    assert fake_client.models.generate_content.call_count == 2


def test_duplicate_detection_also_matches_test_output_tail_errors(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "dup_tail.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Tail fingerprint test")
    db.update_task_status(task.id, TaskStatus.CODING)

    db.increment_iteration(task.id)
    r1 = db.add_work_report(
        task_id=task.id,
        summary="Iter 1",
        test_output_tail="tests/test_x.py:12: AssertionError: expected 200 got 500\nFAILED tests/test_x.py::test_api",
        blockers="",
    )
    db.increment_iteration(task.id)
    r2 = db.add_work_report(
        task_id=task.id,
        summary="Iter 2",
        test_output_tail="tests/test_x.py:12: AssertionError: expected 200 got 500\nFAILED tests/test_x.py::test_api",
        blockers="",
    )
    assert extract_error_signature(r1) == extract_error_signature(r2)
    assert detect_duplicate_blocker(db, task.id) is not None


def test_loop_pauses_cleanly_on_429_exhaustion(tmp_path: Path) -> None:
    db = Database(tmp_path / "rate_limit.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Rate limit pause test")

    fake_client = _make_fake_client(
        [_FakeRateLimitError(), _FakeRateLimitError(), _FakeRateLimitError(), _FakeRateLimitError()]
    )
    planner = GeminiPlanner(
        client=fake_client,
        max_retries=3,
        base_backoff_seconds=0.0,
        sleep_fn=lambda _s: None,
    )

    result = run_task_loop(
        task_id=task.id,
        db=db,
        planner=planner,
        health_check_fn=lambda _h, _p: True,
        output_fn=lambda _s: None,
    )

    assert result.task.status == TaskStatus.PAUSED_FOR_HUMAN
    assert "429" in result.pause_reason


def test_loop_uses_fallback_report_when_agy_omits_submit_work_report(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "loop_fallback.db")
    task = db.create_task(repo_path=str(tmp_path), goal="Fallback inside loop")

    planner = GeminiPlanner(
        client=_make_fake_client(
            [
                PlannerOutput(
                    action=PlannerAction.CONTINUE,
                    next_instruction="Update README",
                    rationale="Single documentation tweak.",
                ),
                PlannerOutput(
                    action=PlannerAction.APPROVE,
                    next_instruction="",
                    rationale="Fallback report confirms completion.",
                ),
            ]
        )
    )

    def _agy_without_mcp_submit(repo_path: str, task_id: str) -> AgyRunResult:
        # Exits cleanly with JSON stdout, but deliberately skips submit_work_report
        payload = {"summary": "Updated README cleanly", "files_changed": ["README.md"]}
        return AgyRunResult(
            success=True,
            returncode=0,
            stdout=json.dumps(payload),
            stderr="",
            parsed_json=payload,
        )

    result = run_task_loop(
        task_id=task.id,
        db=db,
        planner=planner,
        runner_fn=_agy_without_mcp_submit,
        health_check_fn=lambda _h, _p: True,
        output_fn=lambda _s: None,
    )

    assert result.task.status == TaskStatus.DONE
    reports = db.get_work_reports(task.id)
    assert len(reports) == 1
    assert reports[0].summary.startswith("[Fallback report from agy stdout]")


# ---------------------------------------------------------------------------
# CLI integration tests (start, status, and human resume flow)
# ---------------------------------------------------------------------------


def test_cli_status_lists_tasks_and_displays_task_details(tmp_path: Path) -> None:
    db_file = tmp_path / "cli_status.db"
    db = Database(db_file)
    task = db.create_task(
        repo_path=str(tmp_path),
        goal="Inspect status via CLI",
        constraints=["No third-party ORM"],
        max_iterations=3,
    )
    db.update_task_status(task.id, TaskStatus.CODING)
    db.increment_iteration(task.id)
    db.add_work_report(
        task_id=task.id,
        summary="Added initial module",
        files_changed=["mod.py"],
        test_output_tail="1 passed",
        transition_to_reviewing=True,
    )

    runner = CliRunner()

    list_res = runner.invoke(lagrange_cli.app, ["status", "--db", str(db_file)])
    assert list_res.exit_code == 0
    assert task.id in list_res.stdout
    assert "REVIEWING" in list_res.stdout

    detail_res = runner.invoke(
        lagrange_cli.app, ["status", task.id, "--db", str(db_file)]
    )
    assert detail_res.exit_code == 0
    assert "Inspect status via CLI" in detail_res.stdout
    assert "Added initial module" in detail_res.stdout
    assert "1 / 3" in detail_res.stdout


def test_cli_start_creates_task_and_runs_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_file = tmp_path / "cli_start.db"
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    def _fake_loop(
        task_id: str,
        db: Database,
        mcp_host: str | None = None,
        mcp_port: int | None = None,
        output_fn: Any = print,
    ) -> Any:
        db.update_task_status(task_id, TaskStatus.CODING)
        db.increment_iteration(task_id)
        db.add_work_report(
            task_id=task_id,
            summary="Done",
            files_changed=["a.py"],
            transition_to_reviewing=True,
        )
        done_task = db.update_task_status(task_id, TaskStatus.DONE)
        output_fn(f"Task {task_id} completed.")
        return SimpleNamespace(task=done_task, pause_reason="", summary="completed")

    monkeypatch.setattr(lagrange_cli, "run_task_loop", _fake_loop)

    runner = CliRunner()
    res = runner.invoke(
        lagrange_cli.app,
        [
            "start",
            "--repo",
            str(repo_dir),
            "--goal",
            "Create CLI start test",
            "--max-iter",
            "2",
            "--constraint",
            "Keep pure Python",
            "--db",
            str(db_file),
        ],
    )
    assert res.exit_code == 0
    assert "Created task" in res.stdout

    db = Database(db_file)
    tasks = db.list_tasks()
    assert len(tasks) == 1
    assert tasks[0].status == TaskStatus.DONE
    assert tasks[0].constraints == ["Keep pure Python"]
    assert tasks[0].max_iterations == 2


def test_cli_resume_injects_human_feedback_extends_quota_and_completes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_file = tmp_path / "cli_resume.db"
    db = Database(db_file)
    task = db.create_task(
        repo_path=str(tmp_path),
        goal="Recover paused task",
        max_iterations=1,
    )
    # Simulate task paused at quota cap (iteration == max_iterations == 1)
    db.update_task_status(task.id, TaskStatus.CODING)
    db.increment_iteration(task.id)
    db.add_work_report(
        task_id=task.id,
        summary="Hit blocker on iter 1",
        blockers="Missing env flag",
        transition_to_reviewing=True,
    )
    db.update_task_status(
        task.id,
        TaskStatus.PAUSED_FOR_HUMAN,
        reason=MAX_ITERATIONS_REASON,
    )

    planner = GeminiPlanner(
        client=_make_fake_client(
            [
                PlannerOutput(
                    action=PlannerAction.CONTINUE,
                    next_instruction="Apply human guidance and rerun pytest.",
                    rationale="Human provided missing configuration detail.",
                ),
                PlannerOutput(
                    action=PlannerAction.APPROVE,
                    next_instruction="",
                    rationale="Tests pass after applying human guidance.",
                ),
            ]
        )
    )

    def _mock_agy(repo_path: str, task_id: str) -> AgyRunResult:
        db.add_work_report(
            task_id=task_id,
            summary="Applied human guidance, all tests green",
            files_changed=["config.py"],
            test_output_tail="5 passed",
            blockers="",
            transition_to_reviewing=True,
        )
        return AgyRunResult(success=True, returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(
        lagrange_cli,
        "run_task_loop",
        lambda task_id, db, mcp_host=None, mcp_port=None, output_fn=print: run_task_loop(
            task_id=task_id,
            db=db,
            planner=planner,
            runner_fn=_mock_agy,
            health_check_fn=lambda _h, _p: True,
            output_fn=output_fn,
        ),
    )

    runner = CliRunner()
    res = runner.invoke(
        lagrange_cli.app,
        [
            "resume",
            task.id,
            "--feedback",
            "Set TEST_MODE=1 in config fixture",
            "--db",
            str(db_file),
        ],
    )
    assert res.exit_code == 0
    assert "Extended max_iterations" in res.stdout

    final_task = db.get_task(task.id)
    assert final_task.status == TaskStatus.DONE
    assert final_task.max_iterations == 2
    assert final_task.iteration == 2

    human_notes = [
        d.note for d in db.get_decisions(task.id) if d.author == DecisionAuthor.HUMAN
    ]
    assert any("Set TEST_MODE=1 in config fixture" in note for note in human_notes)



