"""Command-line interface for Lagrange (Local MCP Broker & Gemini-Antigravity Loop)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv

from broker.db import Database, get_default_db_path
from broker.mcp_server import DEFAULT_MCP_HOST, DEFAULT_MCP_PORT, DEFAULT_MCP_PATH, run_server
from orchestrator.loop import resolve_mcp_endpoint

load_dotenv()

app = typer.Typer(
    name="lagrange",
    help="Lagrange - Local MCP Context Broker and Gemini-Antigravity Coding Loop.",
    no_args_is_help=True,
    add_completion=False,
)


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _open_db(db_path: Optional[Path]) -> Database:
    resolved = str(db_path) if db_path is not None else get_default_db_path()
    return Database(resolved)


@app.command()
def server(
    host: Optional[str] = typer.Option(
        None,
        "--host",
        help=f"Bind address for the Streamable HTTP MCP server (default: {DEFAULT_MCP_HOST}).",
    ),
    port: Optional[int] = typer.Option(
        None,
        "--port",
        help=f"Port for the Streamable HTTP MCP server (default: {DEFAULT_MCP_PORT}).",
    ),
    db: Optional[Path] = typer.Option(
        None,
        "--db",
        help="Path to the SQLite database file (defaults to LAGRANGE_DB_PATH or lagrange.db).",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Start the local Streamable HTTP MCP broker server."""
    _configure_logging(verbose)
    resolved_host, resolved_port = resolve_mcp_endpoint(host, port)
    db_file = str(db) if db is not None else get_default_db_path()
    typer.echo(
        f"Starting Lagrange MCP server on http://{resolved_host}:{resolved_port}{DEFAULT_MCP_PATH} "
        f"(db: {db_file})"
    )
    run_server(host=resolved_host, port=resolved_port, db_path=db_file)


if __name__ == "__main__":
    app()
