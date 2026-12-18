# Lagrange

Lagrange is a local, zero-cost Python orchestration broker that coordinates Google Gemini as a structured planner with the headless Antigravity CLI (`agy`) as a repository-level coding agent. Named after the gravitational equilibrium point between two orbiting bodies, it anchors shared execution state inside a WAL-mode SQLite database exposed over a local Streamable HTTP MCP server so neither agent carries raw chat transcripts across iterations.

## How it works

Lagrange separates planning, execution, and persistence into four strict layers communicating through compact, schema-validated payloads:

- **Broker (`broker/`)**: SQLite (`lagrange.db`) running with `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=5000`, and `BEGIN IMMEDIATE` write transactions for lock-safe concurrent access between the orchestrator process and the MCP server. Enforces a closed `TaskStatus` state machine (`PLANNING`, `CODING`, `REVIEWING`, `PAUSED_FOR_HUMAN`, `DONE`, `FAILED`) and exposes 5 typed tools over Streamable HTTP at `http://127.0.0.1:8765/mcp` (plus a `GET /health` liveness route).
- **Planner (`orchestrator/planner.py`)**: Calls the Gemini API via `google-genai` (`gemini-3.8-flash` by default, overridable through `GEMINI_MODEL`) with `response_mime_type="application/json"` and `response_json_schema=PlannerOutput.model_json_schema()`. Context assembly is strictly bounded: Gemini receives only the task specification, deduplicated constraints, last 5 decisions, `git diff --stat`, explicit blockers, and a `test_output_tail` truncated to at most 30 lines / 2000 characters. HTTP `429` / `RESOURCE_EXHAUSTED` responses are retried up to 3 times with exponential backoff (`2s`, `4s`, `8s`) before raising `PlannerRateLimitError` and pausing for human review.
- **Headless Coder Runner (`orchestrator/agy_runner.py`)**: Invokes `agy -p <prompt> --output-format json` inside the target `repo_path` with a configurable timeout (`LAGRANGE_AGY_TIMEOUT`, default `300s`) and separate `stdout`/`stderr` capture. Missing binaries, timeouts, and non-zero exits return structured `AgyRunResult` objects rather than crashing the loop. If `agy` exits with code `0` without calling `submit_work_report`, `ensure_work_report` parses `stdout` JSON, captures `git diff --stat`, records a fallback work report, and transitions the task to `REVIEWING` so the loop cannot stall.
- **Orchestration Loop and Guardrails (`orchestrator/loop.py`, `cli.py`)**: Drives the state machine until the task reaches `DONE`, `PAUSED_FOR_HUMAN`, or `FAILED`. Before executing any step, `run_task_loop` verifies local MCP reachability (`GET /health` with `/mcp` probe fallback), enforces a hard `max_iterations` quota cap before starting additional `PLANNING`/`CODING` rounds (while still letting Gemini review and optionally `APPROVE` the final iteration), and compares normalized error/blocker fingerprints across consecutive work reports to break infinite retry loops automatically.

### Architectural flow

```mermaid
flowchart TD
    Operator["Operator via Typer CLI (cli.py)"]

    subgraph ControlPlane["Orchestration Process (orchestrator/loop.py)"]
        PreFlight["Pre-flight Probe (GET /health or /mcp)"]
        GuardQuota{"Quota Check (iteration >= max_iterations)"}
        GuardDup{"Duplicate Blocker Check (last 2 reports)"}
        Planning["PLANNING Step"]
        Coding["CODING Step (increment iteration)"]
        Reviewing["REVIEWING Step"]
        Paused["PAUSED_FOR_HUMAN (print resume summary)"]
        Done["DONE (terminal)"]
    end

    subgraph Brain["Planner (orchestrator/planner.py)"]
        Gemini["Gemini API (gemini-3.8-flash, JSON Schema)"]
        Backoff["429 Exponential Backoff (max 3 retries)"]
    end

    subgraph Hands["Coder Runner (orchestrator/agy_runner.py)"]
        Agy["Headless Subprocess (agy -p ... --output-format json)"]
        Fallback["ensure_work_report (stdout JSON fallback)"]
    end

    subgraph DataPlane["Local Context Broker (broker/)"]
        MCP["Streamable HTTP MCP Server (127.0.0.1:8765/mcp)"]
        SQLite["SQLite WAL Database (tasks, work_reports, decisions)"]
        GitDiff["git diff --stat HEAD (repo_path)"]
    end

    Operator -->|"start / resume"| PreFlight
    PreFlight -->|"reachable"| GuardQuota
    GuardQuota -->|"cap hit in PLANNING/CODING"| Paused
    GuardQuota -->|"budget available"| GuardDup
    GuardDup -->|"identical error signature"| Paused
    GuardDup -->|"distinct or clean"| Planning
    GuardDup -->|"status == CODING"| Coding
    GuardDup -->|"status == REVIEWING"| Reviewing

    Planning -->|"compact task spec + last 5 decisions"| Gemini
    Gemini -->|"HTTP 429"| Backoff
    Backoff -->|"retry"| Gemini
    Backoff -->|"retries exhausted"| Paused
    Gemini -->|"CONTINUE + next_instruction"| Coding
    Gemini -->|"PAUSE_FOR_HUMAN"| Paused

    Coding -->|"spawn in repo_path"| Agy
    Agy -->|"MCP: get_active_task"| MCP
    Agy -->|"MCP: submit_work_report"| MCP
    MCP -->|"capture diff"| GitDiff
    MCP <-->|"BEGIN IMMEDIATE / WAL"| SQLite
    Agy -->|"exit code 0, no report"| Fallback
    Fallback -->|"record fallback report"| SQLite
    Agy -->|"timeout / non-zero / missing binary"| Paused
    Fallback --> Reviewing
    Agy -->|"report recorded -> REVIEWING"| Reviewing

    Reviewing -->|"spec + diff stat + summary + 30-line tail"| Gemini
    Gemini -->|"APPROVE"| Done
    Gemini -->|"CONTINUE (within cap)"| Coding
    Gemini -->|"CONTINUE (at cap)"| Paused

    Paused -->|"resume --feedback (logs human decision)"| Operator
    SQLite -.->|"shared state reads/writes"| ControlPlane
```

### State machine transitions

All status mutations pass through `validate_transition` inside a `BEGIN IMMEDIATE` SQLite transaction:

| Current state | Allowed target states |
| --- | --- |
| `PLANNING` | `CODING`, `PAUSED_FOR_HUMAN`, `FAILED` |
| `CODING` | `REVIEWING`, `PAUSED_FOR_HUMAN`, `FAILED` |
| `REVIEWING` | `CODING`, `DONE`, `PAUSED_FOR_HUMAN`, `FAILED` |
| `PAUSED_FOR_HUMAN` | `PLANNING`, `CODING`, `FAILED` |
| `DONE` | None (terminal) |
| `FAILED` | None (terminal) |

### Exposed MCP tools

| Tool | Purpose |
| --- | --- |
| `get_active_task(task_id)` | Returns goal, constraints, acceptance criteria, `current_instruction`, status, iteration counts, `repo_path`, and the last 3 decisions. |
| `submit_work_report(task_id, summary, files_changed, test_output_tail, blockers)` | Truncates `test_output_tail` (last 30 lines / 2000 chars), captures `git diff --stat`, stores the report, and transitions `CODING -> REVIEWING`. |
| `log_decision(task_id, author, note)` | Appends an immutable note authored by `planner`, `coder`, or `human`. |
| `update_task_status(task_id, status, reason)` | Validates and applies a state transition, recording non-empty reasons in `decisions`. |
| `list_tasks(status)` | Lists recent tasks ordered by `updated_at DESC`, optionally filtered by `TaskStatus`. |

### Current status

All five phases are complete and verified under `pytest`: data models, WAL-mode SQLite persistence, Streamable HTTP MCP broker, Gemini structured planner with `429` exponential backoff, headless `agy` subprocess runner with fallback reporting, continuous orchestration loop with quota and duplicate-error guardrails, Typer CLI (`server`, `start`, `status`, `resume`), and mocked end-to-end test coverage.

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

Copy `.env.example` to `.env` and populate `GEMINI_API_KEY`:

```bash
cp .env.example .env
```

Supported environment variables:

- `GEMINI_API_KEY`: Google Gemini API key (free tier works with `gemini-3.8-flash`).
- `GEMINI_MODEL`: Planner model identifier (default: `gemini-3.8-flash`).
- `LAGRANGE_DB_PATH`: SQLite database path (default: `lagrange.db`).
- `LAGRANGE_MCP_HOST`: MCP bind interface (default: `127.0.0.1`).
- `LAGRANGE_MCP_PORT`: MCP bind port (default: `8765`).
- `LAGRANGE_AGY_TIMEOUT`: Headless `agy` subprocess timeout in seconds (default: `300`).

Never commit `.env` or `.db` / WAL sidecar files; all are excluded via `.gitignore`.

### 3. Register the MCP server with Antigravity

Register the local Streamable HTTP endpoint in Antigravity:

```bash
agy mcp add lagrange http://127.0.0.1:8765/mcp
```

For headless invocations (`agy -p`), explicitly allow the `lagrange` MCP tool namespace in your Antigravity configuration so non-interactive runs do not auto-deny tool calls:

```json
{
  "permissions": {
    "allow": [
      "mcp__lagrange__*"
    ]
  }
}
```

### 4. Start the local MCP server

Run the broker in one terminal:

```bash
python cli.py server
```

The server binds to `http://127.0.0.1:8765/mcp` and exposes `GET http://127.0.0.1:8765/health`.

### 5. Run, inspect, and resume tasks

Start a new bounded task loop against a target repository:

```bash
python cli.py start --repo /path/to/repo --goal "Add /health endpoint with unit tests" --max-iter 3
```

Optional repeatable flags `--constraint "..."` and `--criteria "..."` lock requirements into the task record before iteration 1.

Inspect all recent tasks or drill into a specific task and its latest work report:

```bash
python cli.py status
python cli.py status <task_id>
```

When a task pauses (`PAUSED_FOR_HUMAN`) due to quota cap, duplicate error detection, rate limiting, or planner escalation, inject guidance and resume:

```bash
python cli.py resume <task_id> --feedback "Use pytest tmp_path instead of writing to repo root"
```

If the task paused because `iteration >= max_iterations`, `resume` automatically extends `max_iterations` by `+1` (or by `--extra-iter N` if specified), logs the human decision, resets status to `PLANNING`, and re-enters the loop.

## Running tests

```bash
pytest -v
```

Test suites run completely offline with mocked Gemini API responses and mocked `agy` subprocess invocations:

- `tests/test_db.py`: WAL journal mode verification, CRUD operations, exhaustive allowed/disallowed state-transition matrix, constraint deduplication, and 30-line / 2000-character output truncation.
- `tests/test_mcp_tools.py`: MCP tool registration, end-to-end tool invocations with live `git diff --stat` capture, invalid transition `ToolError` rejection, and `/health` ASGI route checks.
- `tests/test_loop.py`: Gemini structured JSON schema validation, `429` exponential backoff retry and exhaustion, `agy` missing-binary/timeout/non-zero exit handling, stdout fallback work reports, MCP reachability probes, hard quota cap enforcement, duplicate error fingerprinting, and CLI `start`/`status`/`resume` flows.

## Project layout

```text
.
|-- .env.example
|-- .gitignore
|-- pyproject.toml
|-- requirements.txt
|-- README.md
|-- cli.py                 # Typer CLI entrypoint (server, start, status, resume)
|-- broker/
|   |-- __init__.py
|   |-- models.py          # Pydantic schemas, TaskStatus enum, transition rules
|   |-- db.py              # SQLite WAL persistence layer
|   `-- mcp_server.py      # Streamable HTTP MCP server (5 broker tools + /health)
|-- orchestrator/
|   |-- __init__.py
|   |-- planner.py         # Gemini structured-output planner + 429 backoff
|   |-- agy_runner.py      # Headless agy subprocess wrapper + fallback parser
|   `-- loop.py            # State machine loop, MCP probe, quota & duplicate guards
`-- tests/
    |-- test_db.py         # SQLite WAL persistence & state transition tests
    |-- test_mcp_tools.py  # Local MCP tool & Streamable HTTP route tests
    `-- test_loop.py       # Mocked planner, agy runner, loop & CLI tests
```
