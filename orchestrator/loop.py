"""Continuous state-machine orchestration loop with quota and loop-breaking guardrails."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import httpx

from broker.mcp_server import DEFAULT_MCP_HOST, DEFAULT_MCP_PORT, DEFAULT_MCP_PATH
from broker.models import TaskRecord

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
