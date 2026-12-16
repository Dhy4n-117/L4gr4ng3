# Lagrange

Lagrange is a local, free Python broker that sits between Google Gemini and the headless Antigravity CLI (`agy`). Named after the gravitational balance point between two bodies, it keeps the planner and coder in sync over a small SQLite-backed MCP server instead of passing raw chat transcripts back and forth.

## How it works

The project splits responsibilities across three parts:

- **Broker (`broker/`)**: A WAL-mode SQLite database (`lagrange.db`) with strict task state transitions (`PLANNING`, `CODING`, `REVIEWING`, `PAUSED_FOR_HUMAN`, `DONE`, `FAILED`) exposed over a local Streamable HTTP MCP server at `http://127.0.0.1:8765/mcp`.
- **Planner (`orchestrator/planner.py`)**: Calls the Gemini API (`gemini-3.8-flash` by default via `google-genai`) with structured JSON output (`PlannerOutput`). It only sees the task spec, compact decisions, `git diff --stat`, blockers, and a truncated 30-line test tail. Rate limits (`429`) are retried with exponential backoff before pausing for human review.
- **Coder runner (`orchestrator/agy_runner.py`)**: Runs `agy -p ... --output-format json` inside the target repository with a configurable timeout, separate stdout/stderr capture, and a fallback report path if `agy` exits cleanly without calling `submit_work_report`.

### Current status

Phases 1 through 3 are implemented and tested (data model, WAL SQLite store, local MCP server, Gemini planner, and headless `agy` runner). The continuous orchestration loop (`orchestrator/loop.py`) and CLI (`cli.py`) are next.

## Setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
```

On Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your Gemini API key:

```bash
cp .env.example .env
```

Never commit `.env` or any `.db` files; both are ignored by `.gitignore`.

### 3. Register the MCP server with Antigravity

Point `agy` at the local Streamable HTTP endpoint:

```bash
agy mcp add lagrange http://127.0.0.1:8765/mcp
```

For headless runs (`agy -p`), allow the `lagrange` MCP tools in your Antigravity settings so non-interactive sessions do not auto-deny tool calls:

```json
{
  "permissions": {
    "allow": [
      "mcp__lagrange__*"
    ]
  }
}
```

### 4. Run the local MCP server

```bash
python -m broker.mcp_server
```

The server listens on `http://127.0.0.1:8765/mcp` (with a basic health check at `http://127.0.0.1:8765/health`).

## Running tests

```bash
pytest -v
```

## Project layout

```text
.
|-- .env.example
|-- .gitignore
|-- pyproject.toml
|-- requirements.txt
|-- README.md
|-- broker/
|   |-- __init__.py
|   |-- models.py        # Pydantic schemas, TaskStatus enum, transition rules
|   |-- db.py            # SQLite WAL persistence layer
|   `-- mcp_server.py    # Streamable HTTP MCP server (5 broker tools)
|-- orchestrator/
|   |-- __init__.py
|   |-- planner.py       # Gemini structured-output planner + 429 backoff
|   `-- agy_runner.py    # Headless agy subprocess wrapper + fallback parser
`-- tests/
    |-- test_db.py
    `-- test_mcp_tools.py
```
