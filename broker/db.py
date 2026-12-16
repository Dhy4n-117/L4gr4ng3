"""SQLite WAL-mode persistence layer for Lagrange."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from broker.models import (
    DecisionAuthor,
    DecisionRecord,
    TaskRecord,
    TaskStatus,
    WorkReport,
    truncate_test_output,
    utc_now_iso,
    validate_transition,
)

DEFAULT_DB_PATH = "lagrange.db"


def get_default_db_path() -> str:
    """Resolve the database path from environment or default."""
    return os.getenv("LAGRANGE_DB_PATH", DEFAULT_DB_PATH)


class TaskNotFoundError(KeyError):
    """Raised when a requested task_id does not exist in SQLite."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        super().__init__(f"Task not found: {task_id}")


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    repo_path TEXT NOT NULL,
    goal TEXT NOT NULL,
    constraints TEXT NOT NULL DEFAULT '[]',
    acceptance_criteria TEXT NOT NULL DEFAULT '[]',
    current_instruction TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    iteration INTEGER NOT NULL DEFAULT 0,
    max_iterations INTEGER NOT NULL DEFAULT 3,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS work_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    summary TEXT NOT NULL,
    files_changed TEXT NOT NULL DEFAULT '[]',
    git_diff_stat TEXT NOT NULL DEFAULT '',
    test_output_tail TEXT NOT NULL DEFAULT '',
    blockers TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    author TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_work_reports_task_id ON work_reports(task_id, id);
CREATE INDEX IF NOT EXISTS idx_decisions_task_id ON decisions(task_id, id);
CREATE INDEX IF NOT EXISTS idx_tasks_status_updated ON tasks(status, updated_at);
"""


class Database:
    """SQLite persistence layer configured with WAL mode for safe concurrent access."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved = db_path if db_path is not None else get_default_db_path()
        self.db_path = Path(resolved)
        if self.db_path.parent and str(self.db_path.parent) not in ("", "."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            if immediate:
                conn.execute("BEGIN IMMEDIATE;")
            else:
                conn.execute("BEGIN;")
            yield conn
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and indexes if they do not exist, ensuring WAL mode."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        finally:
            conn.close()

    def get_journal_mode(self) -> str:
        """Return the active SQLite journal_mode (expected: 'wal')."""
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=row["id"],
            repo_path=row["repo_path"],
            goal=row["goal"],
            constraints=json.loads(row["constraints"] or "[]"),
            acceptance_criteria=json.loads(row["acceptance_criteria"] or "[]"),
            current_instruction=row["current_instruction"] or "",
            status=TaskStatus(row["status"]),
            iteration=int(row["iteration"]),
            max_iterations=int(row["max_iterations"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_work_report(row: sqlite3.Row) -> WorkReport:
        return WorkReport(
            id=int(row["id"]),
            task_id=row["task_id"],
            iteration=int(row["iteration"]),
            summary=row["summary"],
            files_changed=json.loads(row["files_changed"] or "[]"),
            git_diff_stat=row["git_diff_stat"] or "",
            test_output_tail=row["test_output_tail"] or "",
            blockers=row["blockers"] or "",
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_decision(row: sqlite3.Row) -> DecisionRecord:
        return DecisionRecord(
            id=int(row["id"]),
            task_id=row["task_id"],
            author=DecisionAuthor(row["author"]),
            note=row["note"],
            created_at=row["created_at"],
        )

    def create_task(
        self,
        repo_path: str,
        goal: str,
        constraints: list[str] | None = None,
        acceptance_criteria: list[str] | None = None,
        max_iterations: int = 3,
        current_instruction: str = "",
        task_id: str | None = None,
    ) -> TaskRecord:
        """Create a new task in PLANNING state."""
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        tid = task_id or str(uuid.uuid4())
        now = utc_now_iso()
        constraints_list = list(constraints or [])
        criteria_list = list(acceptance_criteria or [])

        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, repo_path, goal, constraints, acceptance_criteria,
                    current_instruction, status, iteration, max_iterations,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    repo_path,
                    goal,
                    json.dumps(constraints_list),
                    json.dumps(criteria_list),
                    current_instruction,
                    TaskStatus.PLANNING.value,
                    0,
                    max_iterations,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (tid,)).fetchone()
            return self._row_to_task(row)

    def get_task(self, task_id: str) -> TaskRecord:
        """Fetch a task by ID or raise TaskNotFoundError."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(task_id)
            return self._row_to_task(row)

    def list_tasks(
        self,
        status: TaskStatus | str | None = None,
        limit: int = 50,
    ) -> list[TaskRecord]:
        """List recent tasks, optionally filtered by status."""
        with self._connect() as conn:
            if status is not None:
                status_enum = (
                    status if isinstance(status, TaskStatus) else TaskStatus(status)
                )
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status_enum.value, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tasks ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_task(r) for r in rows]

    def update_task_status(
        self,
        task_id: str,
        new_status: TaskStatus | str,
        reason: str = "",
        author: DecisionAuthor | str = DecisionAuthor.PLANNER,
    ) -> TaskRecord:
        """Validate and apply a state transition atomically."""
        target = (
            new_status
            if isinstance(new_status, TaskStatus)
            else TaskStatus(new_status)
        )
        author_enum = (
            author if isinstance(author, DecisionAuthor) else DecisionAuthor(author)
        )

        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(task_id)

            current = TaskStatus(row["status"])
            validate_transition(current, target)

            now = utc_now_iso()
            conn.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                (target.value, now, task_id),
            )
            if reason.strip():
                conn.execute(
                    "INSERT INTO decisions (task_id, author, note, created_at) VALUES (?, ?, ?, ?)",
                    (task_id, author_enum.value, f"[{target.value}] {reason.strip()}", now),
                )
            updated = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            return self._row_to_task(updated)

    def update_task_instruction(
        self,
        task_id: str,
        instruction: str,
        new_constraints: list[str] | None = None,
    ) -> TaskRecord:
        """Update current_instruction and optionally append deduplicated constraints."""
        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(task_id)

            existing_constraints: list[str] = json.loads(row["constraints"] or "[]")
            if new_constraints:
                seen = set(existing_constraints)
                for item in new_constraints:
                    cleaned = item.strip()
                    if cleaned and cleaned not in seen:
                        existing_constraints.append(cleaned)
                        seen.add(cleaned)

            now = utc_now_iso()
            conn.execute(
                """
                UPDATE tasks
                SET current_instruction = ?, constraints = ?, updated_at = ?
                WHERE id = ?
                """,
                (instruction, json.dumps(existing_constraints), now, task_id),
            )
            updated = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            return self._row_to_task(updated)

    def increment_iteration(self, task_id: str) -> TaskRecord:
        """Atomically increment the task iteration counter."""
        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(task_id)

            now = utc_now_iso()
            conn.execute(
                "UPDATE tasks SET iteration = iteration + 1, updated_at = ? WHERE id = ?",
                (now, task_id),
            )
            updated = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            return self._row_to_task(updated)

    def extend_max_iterations(self, task_id: str, additional: int = 1) -> TaskRecord:
        """Increase a task's max_iterations ceiling by `additional` (used on human resume)."""
        if additional < 1:
            raise ValueError("additional iterations must be at least 1.")
        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(task_id)

            now = utc_now_iso()
            conn.execute(
                "UPDATE tasks SET max_iterations = max_iterations + ?, updated_at = ? WHERE id = ?",
                (additional, now, task_id),
            )
            updated = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            return self._row_to_task(updated)

    def add_work_report(
        self,
        task_id: str,
        summary: str,
        files_changed: list[str] | None = None,
        git_diff_stat: str = "",
        test_output_tail: str = "",
        blockers: str = "",
        iteration: int | None = None,
        transition_to_reviewing: bool = False,
    ) -> WorkReport:
        """Persist a coder work report, strictly truncating test_output_tail."""
        truncated_tail = truncate_test_output(test_output_tail)
        files_list = list(files_changed or [])

        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(task_id)

            current_status = TaskStatus(row["status"])
            if transition_to_reviewing:
                validate_transition(current_status, TaskStatus.REVIEWING)

            report_iter = int(row["iteration"]) if iteration is None else int(iteration)
            now = utc_now_iso()
            cursor = conn.execute(
                """
                INSERT INTO work_reports (
                    task_id, iteration, summary, files_changed,
                    git_diff_stat, test_output_tail, blockers, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    report_iter,
                    summary,
                    json.dumps(files_list),
                    git_diff_stat,
                    truncated_tail,
                    blockers,
                    now,
                ),
            )

            if transition_to_reviewing:
                conn.execute(
                    "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                    (TaskStatus.REVIEWING.value, now, task_id),
                )
            else:
                conn.execute(
                    "UPDATE tasks SET updated_at = ? WHERE id = ?",
                    (now, task_id),
                )

            report_row = conn.execute(
                "SELECT * FROM work_reports WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            return self._row_to_work_report(report_row)

    def get_work_reports(self, task_id: str) -> list[WorkReport]:
        """Return all work reports for a task in chronological order."""
        # Verify task exists first
        self.get_task(task_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM work_reports WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
            return [self._row_to_work_report(r) for r in rows]

    def get_latest_work_report(self, task_id: str) -> WorkReport | None:
        """Return the most recent work report for a task, or None."""
        self.get_task(task_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM work_reports WHERE task_id = ? ORDER BY id DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            return self._row_to_work_report(row) if row else None

    def get_recent_work_reports(self, task_id: str, limit: int = 2) -> list[WorkReport]:
        """Return up to `limit` most recent work reports, newest first."""
        self.get_task(task_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM work_reports WHERE task_id = ? ORDER BY id DESC LIMIT ?",
                (task_id, limit),
            ).fetchall()
            return [self._row_to_work_report(r) for r in rows]

    def log_decision(
        self,
        task_id: str,
        author: DecisionAuthor | str,
        note: str,
    ) -> DecisionRecord:
        """Append a compact architectural note, constraint, or human guidance."""
        author_enum = (
            author if isinstance(author, DecisionAuthor) else DecisionAuthor(author)
        )
        if not note.strip():
            raise ValueError("Decision note cannot be empty.")

        with self._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT id FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(task_id)

            now = utc_now_iso()
            cursor = conn.execute(
                """
                INSERT INTO decisions (task_id, author, note, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (task_id, author_enum.value, note.strip(), now),
            )
            conn.execute(
                "UPDATE tasks SET updated_at = ? WHERE id = ?", (now, task_id)
            )
            decision_row = conn.execute(
                "SELECT * FROM decisions WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
            return self._row_to_decision(decision_row)

    def get_decisions(
        self,
        task_id: str,
        limit: int | None = None,
    ) -> list[DecisionRecord]:
        """Return decisions for a task in chronological order (optionally last `limit`)."""
        self.get_task(task_id)
        with self._connect() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM decisions
                        WHERE task_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    ) sub ORDER BY id ASC
                    """,
                    (task_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM decisions WHERE task_id = ? ORDER BY id ASC",
                    (task_id,),
                ).fetchall()
            return [self._row_to_decision(r) for r in rows]

    def get_active_task_payload(self, task_id: str, decisions_limit: int = 3) -> dict:
        """Build the compact structured state dictionary exposed via MCP."""
        task = self.get_task(task_id)
        recent_decisions = self.get_decisions(task_id, limit=decisions_limit)
        return {
            "task_id": task.id,
            "repo_path": task.repo_path,
            "goal": task.goal,
            "constraints": task.constraints,
            "acceptance_criteria": task.acceptance_criteria,
            "current_instruction": task.current_instruction,
            "status": task.status.value,
            "iteration": task.iteration,
            "max_iterations": task.max_iterations,
            "recent_decisions": [
                {
                    "id": d.id,
                    "author": d.author.value,
                    "note": d.note,
                    "created_at": d.created_at,
                }
                for d in recent_decisions
            ],
        }
