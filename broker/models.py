"""Pydantic schemas and strict state-machine definitions for Lagrange."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    """Lifecycle states for a Lagrange orchestration task."""

    PLANNING = "PLANNING"
    CODING = "CODING"
    REVIEWING = "REVIEWING"
    PAUSED_FOR_HUMAN = "PAUSED_FOR_HUMAN"
    DONE = "DONE"
    FAILED = "FAILED"


ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.PLANNING: frozenset(
        {TaskStatus.CODING, TaskStatus.PAUSED_FOR_HUMAN, TaskStatus.FAILED}
    ),
    TaskStatus.CODING: frozenset(
        {TaskStatus.REVIEWING, TaskStatus.PAUSED_FOR_HUMAN, TaskStatus.FAILED}
    ),
    TaskStatus.REVIEWING: frozenset(
        {
            TaskStatus.CODING,
            TaskStatus.DONE,
            TaskStatus.PAUSED_FOR_HUMAN,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.PAUSED_FOR_HUMAN: frozenset(
        {TaskStatus.PLANNING, TaskStatus.CODING, TaskStatus.FAILED}
    ),
    TaskStatus.DONE: frozenset(),
    TaskStatus.FAILED: frozenset(),
}

TERMINAL_STATUSES: frozenset[TaskStatus] = frozenset(
    {TaskStatus.DONE, TaskStatus.FAILED}
)


class InvalidStateTransitionError(ValueError):
    """Raised when an invalid task status transition is attempted."""

    def __init__(self, current: TaskStatus, target: TaskStatus) -> None:
        self.current = current
        self.target = target
        allowed = sorted(s.value for s in ALLOWED_TRANSITIONS[current])
        allowed_str = ", ".join(allowed) if allowed else "none (terminal state)"
        super().__init__(
            f"Invalid state transition: {current.value} -> {target.value}. "
            f"Allowed from {current.value}: {allowed_str}."
        )


def validate_transition(current: TaskStatus, target: TaskStatus) -> None:
    """Strictly enforce allowed TaskStatus state transitions."""
    if target not in ALLOWED_TRANSITIONS[current]:
        raise InvalidStateTransitionError(current, target)


class DecisionAuthor(str, Enum):
    """Author of a recorded architectural decision or feedback note."""

    PLANNER = "planner"
    CODER = "coder"
    HUMAN = "human"


class PlannerAction(str, Enum):
    """Action returned by the Gemini Planner."""

    CONTINUE = "CONTINUE"
    APPROVE = "APPROVE"
    PAUSE_FOR_HUMAN = "PAUSE_FOR_HUMAN"


class TaskRecord(BaseModel):
    """Persisted task record in SQLite."""

    id: str
    repo_path: str
    goal: str
    constraints: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    current_instruction: str = ""
    status: TaskStatus = TaskStatus.PLANNING
    iteration: int = 0
    max_iterations: int = 3
    created_at: str
    updated_at: str


class WorkReport(BaseModel):
    """Compact work report submitted by the coder after an iteration."""

    id: int | None = None
    task_id: str
    iteration: int
    summary: str
    files_changed: list[str] = Field(default_factory=list)
    git_diff_stat: str = ""
    test_output_tail: str = ""
    blockers: str = ""
    created_at: str


class DecisionRecord(BaseModel):
    """Compact architectural note, constraint, or human feedback entry."""

    id: int | None = None
    task_id: str
    author: DecisionAuthor
    note: str
    created_at: str


class PlannerOutput(BaseModel):
    """Structured JSON output contract for the Gemini Planner."""

    action: PlannerAction
    next_instruction: str = Field(
        default="",
        description=(
            "Concrete, scoped coding instruction for Antigravity "
            "(must be empty when action is APPROVE or PAUSE_FOR_HUMAN)."
        ),
    )
    rationale: str = Field(
        description="Concise 1-2 sentence explanation of the decision."
    )
    new_constraints: list[str] = Field(
        default_factory=list,
        description="Optional list of new constraints to lock into the task.",
    )


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def truncate_test_output(
    text: str,
    max_lines: int = 30,
    max_chars: int = 2000,
) -> str:
    """Strictly truncate test output to at most the last `max_lines` lines and `max_chars` chars."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.splitlines()
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    result = "\n".join(lines)
    if len(result) > max_chars:
        result = result[-max_chars:]
    return result
