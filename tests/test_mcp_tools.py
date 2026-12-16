"""Tests for the Lagrange local MCP server tools and Streamable-HTTP app."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult

from broker.db import Database
from broker.mcp_server import create_mcp_server
from broker.models import TaskStatus


def _extract_tool_data(result: CallToolResult) -> Any:
    """Extract structured JSON payload from an MCP CallToolResult."""
    assert not result.is_error, f"Unexpected tool error: {result.content}"
    if result.structured_content is not None:
        if "result" in result.structured_content and len(result.structured_content) == 1:
            return result.structured_content["result"]
        return result.structured_content
    texts = [block.text for block in result.content if hasattr(block, "text")]
    assert texts, "Expected text content in CallToolResult"
    return json.loads(texts[0])


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@lagrange.local"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Lagrange Test"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "hello.py").write_text("print('hello')\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    # Modify tracked file so `git diff --stat` is non-empty
    (repo_dir / "hello.py").write_text(
        "print('hello')\nprint('lagrange')\n", encoding="utf-8"
    )


async def test_mcp_registers_exact_five_tools(tmp_path: Path) -> None:
    db = Database(tmp_path / "mcp.db")
    server = create_mcp_server(db)
    tools = await server.list_tools()
    tool_names = {tool.name for tool in tools}
    assert tool_names == {
        "get_active_task",
        "submit_work_report",
        "log_decision",
        "update_task_status",
        "list_tasks",
    }


async def test_mcp_tools_end_to_end_with_git_diff_and_truncation(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "sample_repo"
    _init_git_repo(repo_dir)

    db = Database(tmp_path / "mcp.db")
    server = create_mcp_server(db)

    task = db.create_task(
        repo_path=str(repo_dir),
        goal="Update greeting message",
        constraints=["Keep stdout single-line friendly"],
        acceptance_criteria=["hello.py prints lagrange"],
        current_instruction="Add a second print line in hello.py",
    )

    # Log 4 decisions; get_active_task should return only the last 3
    for idx in range(1, 5):
        res = await server.call_tool(
            "log_decision",
            {"task_id": task.id, "author": "planner", "note": f"Note {idx}"},
        )
        data = _extract_tool_data(res)
        assert data["note"] == f"Note {idx}"

    active_res = await server.call_tool("get_active_task", {"task_id": task.id})
    active = _extract_tool_data(active_res)
    assert active["goal"] == "Update greeting message"
    assert active["current_instruction"] == "Add a second print line in hello.py"
    assert active["status"] == "PLANNING"
    assert [d["note"] for d in active["recent_decisions"]] == [
        "Note 2",
        "Note 3",
        "Note 4",
    ]

    # Transition PLANNING -> CODING via update_task_status
    status_res = await server.call_tool(
        "update_task_status",
        {"task_id": task.id, "status": "CODING", "reason": "Plan approved"},
    )
    status_data = _extract_tool_data(status_res)
    assert status_data["status"] == "CODING"

    # Submit work report with 45 lines of test output -> truncated to 30 lines + git diff captured
    db.increment_iteration(task.id)
    raw_output = "\n".join(f"test-line-{i}" for i in range(1, 46))
    report_res = await server.call_tool(
        "submit_work_report",
        {
            "task_id": task.id,
            "summary": "Added lagrange greeting",
            "files_changed": ["hello.py"],
            "test_output_tail": raw_output,
            "blockers": "",
        },
    )
    report = _extract_tool_data(report_res)
    assert report["status"] == "REVIEWING"
    assert report["iteration"] == 1
    assert "hello.py" in report["git_diff_stat"]
    tail_lines = report["test_output_tail"].splitlines()
    assert len(tail_lines) == 30
    assert tail_lines[0] == "test-line-16"
    assert tail_lines[-1] == "test-line-45"

    # list_tasks filtered by REVIEWING
    list_res = await server.call_tool("list_tasks", {"status": "REVIEWING"})
    listed = _extract_tool_data(list_res)
    assert len(listed) == 1
    assert listed[0]["task_id"] == task.id
    assert listed[0]["status"] == "REVIEWING"


async def test_mcp_update_status_rejects_invalid_transition(tmp_path: Path) -> None:
    db = Database(tmp_path / "mcp.db")
    server = create_mcp_server(db)
    task = db.create_task(repo_path=str(tmp_path), goal="Invalid move test")

    # PLANNING -> DONE is illegal
    with pytest.raises(ToolError, match="Invalid state transition"):
        await server.call_tool(
            "update_task_status",
            {"task_id": task.id, "status": "DONE"},
        )
    assert db.get_task(task.id).status == TaskStatus.PLANNING


async def test_streamable_http_health_route(tmp_path: Path) -> None:
    db = Database(tmp_path / "mcp.db")
    server = create_mcp_server(db)
    app = server.streamable_http_app(streamable_http_path="/mcp")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8765"
    ) as client:
        response = await client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["service"] == "lagrange"
