"""Unit tests for Lagrange SQLite persistence layer and state machine."""

from __future__ import annotations

from pathlib import Path

import pytest

from broker.db import Database, TaskNotFoundError
from broker.models import (
    ALLOWED_TRANSITIONS,
    DecisionAuthor,
    InvalidStateTransitionError,
    TaskStatus,
    truncate_test_output,
)


@pytest.fixture
def db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_lagrange.db")


def test_wal_mode_enabled(db: Database) -> None:
    assert db.get_journal_mode() == "wal"


def test_create_and_get_task(db: Database) -> None:
    task = db.create_task(
        repo_path="/tmp/demo",
        goal="Add health endpoint",
        constraints=["No new dependencies"],
        acceptance_criteria=["GET /health returns 200"],
        max_iterations=4,
    )
    fetched = db.get_task(task.id)
    assert fetched.id == task.id
    assert fetched.repo_path == "/tmp/demo"
    assert fetched.goal == "Add health endpoint"
    assert fetched.constraints == ["No new dependencies"]
    assert fetched.acceptance_criteria == ["GET /health returns 200"]
    assert fetched.status == TaskStatus.PLANNING
    assert fetched.iteration == 0
    assert fetched.max_iterations == 4


def test_get_missing_task_raises(db: Database) -> None:
    with pytest.raises(TaskNotFoundError):
        db.get_task("nonexistent-id")


def test_list_tasks_and_status_filter(db: Database) -> None:
    t1 = db.create_task(repo_path="/r1", goal="Goal 1")
    t2 = db.create_task(repo_path="/r2", goal="Goal 2")
    db.update_task_status(t2.id, TaskStatus.CODING)

    all_tasks = db.list_tasks()
    assert len(all_tasks) == 2

    coding_tasks = db.list_tasks(status=TaskStatus.CODING)
    assert [t.id for t in coding_tasks] == [t2.id]

    planning_tasks = db.list_tasks(status="PLANNING")
    assert [t.id for t in planning_tasks] == [t1.id]


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (src, dst)
        for src, allowed in ALLOWED_TRANSITIONS.items()
        for dst in allowed
    ],
)
def test_all_allowed_transitions_succeed(
    tmp_path: Path, source: TaskStatus, target: TaskStatus
) -> None:
    db = Database(tmp_path / f"trans_{source.value}_{target.value}.db")
    task = db.create_task(repo_path="/repo", goal="Test transitions")

    # Walk task from PLANNING to `source` via valid paths
    if source == TaskStatus.CODING:
        db.update_task_status(task.id, TaskStatus.CODING)
    elif source == TaskStatus.REVIEWING:
        db.update_task_status(task.id, TaskStatus.CODING)
        db.update_task_status(task.id, TaskStatus.REVIEWING)
    elif source == TaskStatus.PAUSED_FOR_HUMAN:
        db.update_task_status(task.id, TaskStatus.PAUSED_FOR_HUMAN)

    updated = db.update_task_status(task.id, target, reason="valid transition")
    assert updated.status == target


@pytest.mark.parametrize(
    ("source", "target"),
    [
        (src, dst)
        for src, allowed in ALLOWED_TRANSITIONS.items()
        for dst in TaskStatus
        if dst not in allowed
    ],
)
def test_all_disallowed_transitions_raise(
    tmp_path: Path, source: TaskStatus, target: TaskStatus
) -> None:
    db = Database(tmp_path / f"invalid_{source.value}_{target.value}.db")
    task = db.create_task(repo_path="/repo", goal="Test invalid transitions")

    if source == TaskStatus.CODING:
        db.update_task_status(task.id, TaskStatus.CODING)
    elif source == TaskStatus.REVIEWING:
        db.update_task_status(task.id, TaskStatus.CODING)
        db.update_task_status(task.id, TaskStatus.REVIEWING)
    elif source == TaskStatus.PAUSED_FOR_HUMAN:
        db.update_task_status(task.id, TaskStatus.PAUSED_FOR_HUMAN)
    elif source == TaskStatus.DONE:
        db.update_task_status(task.id, TaskStatus.CODING)
        db.update_task_status(task.id, TaskStatus.REVIEWING)
        db.update_task_status(task.id, TaskStatus.DONE)
    elif source == TaskStatus.FAILED:
        db.update_task_status(task.id, TaskStatus.FAILED)

    with pytest.raises(InvalidStateTransitionError):
        db.update_task_status(task.id, target)


def test_update_instruction_deduplicates_constraints(db: Database) -> None:
    task = db.create_task(
        repo_path="/repo",
        goal="Refactor parser",
        constraints=["Keep Python 3.11 compatibility"],
    )
    updated = db.update_task_instruction(
        task.id,
        "Update parser.py to handle empty lines.",
        new_constraints=["Keep Python 3.11 compatibility", "Add unit tests"],
    )
    assert updated.current_instruction == "Update parser.py to handle empty lines."
    assert updated.constraints == [
        "Keep Python 3.11 compatibility",
        "Add unit tests",
    ]


def test_work_report_truncation_lines_and_chars(db: Database) -> None:
    task = db.create_task(repo_path="/repo", goal="Test truncation")
    db.update_task_status(task.id, TaskStatus.CODING)
    db.increment_iteration(task.id)

    # 60 lines -> should keep only last 30
    long_lines = "\n".join(f"line-{i}" for i in range(1, 61))
    report = db.add_work_report(
        task_id=task.id,
        summary="Ran tests",
        files_changed=["app.py"],
        git_diff_stat=" app.py | 5 +++--",
        test_output_tail=long_lines,
        blockers="",
        transition_to_reviewing=True,
    )
    lines = report.test_output_tail.splitlines()
    assert len(lines) == 30
    assert lines[0] == "line-31"
    assert lines[-1] == "line-60"
    assert db.get_task(task.id).status == TaskStatus.REVIEWING

    # Over 2000 chars -> strictly <= 2000 chars, keeping the tail
    huge = "x" * 5000 + "TAIL_MARKER"
    truncated = truncate_test_output(huge)
    assert len(truncated) == 2000
    assert truncated.endswith("TAIL_MARKER")


def test_decisions_and_active_task_payload(db: Database) -> None:
    task = db.create_task(repo_path="/repo", goal="Build feature")
    for i in range(1, 6):
        db.log_decision(task.id, DecisionAuthor.PLANNER, f"Decision {i}")

    all_decisions = db.get_decisions(task.id)
    assert len(all_decisions) == 5

    payload = db.get_active_task_payload(task.id)
    assert payload["task_id"] == task.id
    assert [d["note"] for d in payload["recent_decisions"]] == [
        "Decision 3",
        "Decision 4",
        "Decision 5",
    ]
