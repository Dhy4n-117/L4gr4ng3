"""Gemini API Planner using the official google-genai SDK with structured JSON output."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from broker.models import (
    DecisionRecord,
    PlannerAction,
    PlannerOutput,
    TaskRecord,
    WorkReport,
    truncate_test_output,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"

_SYSTEM_INSTRUCTION = (
    "You are the Lagrange Planner (the Brain) coordinating a headless coding agent "
    "(Antigravity, the Hands) via a compact local MCP context broker.\n"
    "Rules:\n"
    "- Keep instructions concrete, tightly scoped, and verifiable with tests.\n"
    "- Never ask for raw file dumps; rely on summaries, git diff --stat, blockers, and test tails.\n"
    "- Choose CONTINUE when clear next coding/fixing steps remain, providing a concrete next_instruction.\n"
    "- Choose APPROVE only when the goal and acceptance criteria are satisfied and tests pass; "
    "leave next_instruction empty.\n"
    "- Choose PAUSE_FOR_HUMAN when requirements are ambiguous, credentials/external access are needed, "
    "or a blocker requires human intervention; leave next_instruction empty.\n"
    "- Provide a concise 1-2 sentence rationale and only add genuinely useful new_constraints."
)


class PlannerError(RuntimeError):
    """Base error for Gemini Planner failures."""


class PlannerRateLimitError(PlannerError):
    """Raised when Gemini API returns HTTP 429 and exhausts all backoff retries."""


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / RESOURCE_EXHAUSTED rate-limit errors from google-genai."""
    code = getattr(exc, "code", None)
    if code == 429 or str(code) == "429":
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    status = str(getattr(exc, "status", "")).upper()
    if "RESOURCE_EXHAUSTED" in status:
        return True
    message = str(exc).upper()
    return "429" in message or "RESOURCE_EXHAUSTED" in message or "RATE LIMIT" in message


def build_planner_prompt(
    task: TaskRecord,
    recent_decisions: list[DecisionRecord],
    latest_report: WorkReport | None = None,
) -> str:
    """Assemble a compact, token-bloat-free prompt from structured broker state.

    Never includes raw source files or full build logs.
    """
    lines: list[str] = [
        f"Mode: {'REVIEWING coder work report' if latest_report else 'INITIAL PLANNING'}",
        f"Goal: {task.goal}",
        f"Iteration: {task.iteration} / {task.max_iterations}",
    ]

    if task.constraints:
        lines.append("Constraints:")
        for item in task.constraints:
            lines.append(f"- {item}")

    if task.acceptance_criteria:
        lines.append("Acceptance Criteria:")
        for item in task.acceptance_criteria:
            lines.append(f"- {item}")

    if task.current_instruction:
        lines.append(f"Previous Instruction: {task.current_instruction}")

    if recent_decisions:
        lines.append("Recent Decisions (newest last):")
        for decision in recent_decisions[-5:]:
            lines.append(f"- [{decision.author.value}] {decision.note}")

    if latest_report is not None:
        lines.append("")
        lines.append(f"Latest Work Report (iteration {latest_report.iteration}):")
        lines.append(f"Summary: {latest_report.summary}")
        files_str = (
            ", ".join(latest_report.files_changed)
            if latest_report.files_changed
            else "(none reported)"
        )
        lines.append(f"Files Changed: {files_str}")
        if latest_report.git_diff_stat:
            lines.append("Git Diff Stat:")
            lines.append(latest_report.git_diff_stat)
        if latest_report.blockers:
            lines.append(f"Blockers: {latest_report.blockers}")
        if latest_report.test_output_tail:
            safe_tail = truncate_test_output(latest_report.test_output_tail)
            lines.append("Test Output Tail:")
            lines.append(safe_tail)

    return "\n".join(lines)


class GeminiPlanner:
    """Structured-output planner backed by Google Gemini via `google-genai`."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        max_retries: int = 3,
        base_backoff_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv()
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._sleep = sleep_fn

        if client is not None:
            self._client = client
        else:
            resolved_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
            if not resolved_key:
                raise PlannerError(
                    "GEMINI_API_KEY is not set. Add it to your .env file or environment."
                )
            self._client = genai.Client(api_key=resolved_key)

    def plan(
        self,
        task: TaskRecord,
        recent_decisions: list[DecisionRecord],
        latest_report: WorkReport | None = None,
    ) -> PlannerOutput:
        """Request the next structured decision from Gemini with 429 exponential backoff."""
        prompt = build_planner_prompt(
            task=task,
            recent_decisions=recent_decisions,
            latest_report=latest_report,
        )
        config = types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_json_schema=PlannerOutput.model_json_schema(),
            temperature=0.2,
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
                return self._parse_response(response)
            except genai_errors.APIError as exc:
                if _is_rate_limit_error(exc):
                    last_exc = exc
                    if attempt < self.max_retries:
                        delay = self.base_backoff_seconds * (2**attempt)
                        logger.warning(
                            "Gemini 429 rate limit hit (attempt %d/%d); backing off %.1fs.",
                            attempt + 1,
                            self.max_retries,
                            delay,
                        )
                        self._sleep(delay)
                        continue
                    raise PlannerRateLimitError(
                        f"Gemini API rate-limited (429) after {self.max_retries} retries."
                    ) from exc
                raise PlannerError(f"Gemini API error ({exc.code}): {exc.message}") from exc
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    last_exc = exc
                    if attempt < self.max_retries:
                        delay = self.base_backoff_seconds * (2**attempt)
                        logger.warning(
                            "Gemini 429 rate limit hit (attempt %d/%d); backing off %.1fs.",
                            attempt + 1,
                            self.max_retries,
                            delay,
                        )
                        self._sleep(delay)
                        continue
                    raise PlannerRateLimitError(
                        f"Gemini API rate-limited (429) after {self.max_retries} retries."
                    ) from exc
                raise

        raise PlannerRateLimitError(
            f"Gemini API rate-limited (429) after {self.max_retries} retries."
        ) from last_exc

    @staticmethod
    def _parse_response(response: Any) -> PlannerOutput:
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise PlannerError("Gemini returned an empty response body.")
        try:
            parsed = PlannerOutput.model_validate_json(raw_text)
        except ValidationError as exc:
            raise PlannerError(
                f"Gemini response failed PlannerOutput schema validation: {exc}"
            ) from exc

        # Enforce schema contract: next_instruction must be empty for APPROVE / PAUSE_FOR_HUMAN
        if parsed.action in (PlannerAction.APPROVE, PlannerAction.PAUSE_FOR_HUMAN):
            parsed.next_instruction = ""
        else:
            parsed.next_instruction = parsed.next_instruction.strip()
        return parsed
