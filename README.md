# Role Scout

A Python pipeline that pulls job postings from public ATS boards, filters out the noise deterministically, and uses a tool-calling LLM agent to score what's left against your resume, rubric, and past application notes.

It also ships with a local stdio MCP server and an eval harness for testing prompt and model changes.

## How it works

I built this in two stages because sending every open role straight to an LLM is slow, noisy, and wastes tokens.

```mermaid
flowchart TD
    ATS["Greenhouse / Lever / Ashby\n+ Remotive / Himalayas"] --> Fetch["Stage 1: Fetch & Parse\n(fetchers/)"]
    Fetch --> Filter["SQLite Dedup + Regex Filters\n(db.py, filters.py)"]
    Filter --> Cluster["Stage 1.5: Role Clustering\n+ Company Round-Robin\n(clustering.py)"]
    Cluster --> Mode{"Stage 2 Mode"}
    Mode -->|agent| Agent["Tool-Calling ReAct Loop\n(agent.py)"]
    Mode -->|single_shot| Scorer["Single-Shot Scorer\n(Gemini / Claude / Ollama)"]
    Agent <--> Tools["Read/Write Tools\n(profile, resumes, history)"]
    Agent --> Out["SQLite DB + Daily Markdown Digest"]
    Scorer --> Out
    Tools --> MCP["Local MCP Server\n(mcp_server.py)"]
    Out --> MCP
```

**Stage 1 (deterministic, no LLM calls):**
- Pulls active postings concurrently from public Greenhouse, Lever, and Ashby JSON APIs, plus Remotive and Himalayas.
- Skips anything already seen in SQLite (`data/jobs.db`) or already tracked in `APPLICATIONS.md`.
- Filters by title and location regexes from `config.yaml`.

**Stage 1.5 (role-family clustering & company interleaving):**
- Groups regional/vertical clones of the same role family at a company (via normalized title and JD shingle similarity) into a single `RoleCluster`, keeping divergent specialist tracks separate.
- Matches new openings against role families scored within the past 30 days in SQLite and surfaces them under `New Openings for Previously Scored Roles` without re-spending LLM calls.
- Interleaves fresh clusters round-robin across companies before applying `max_jobs_per_run`, so one company with many postings cannot crowd out others.

**Stage 2 (LLM scoring):**
- **Agent mode (default):** `role_scout/agent.py` implements a straightforward ReAct loop directly on the `google-genai` SDK (no LangChain/LangGraph). The agent reads your rubric, picks the right resume variant, checks past `APPLICATIONS.md` notes for calibration, and returns a Pydantic-validated `ScoreResult` plus a full execution trace. It handles `429`/`503` retries, request pacing, and falling back across a list of backup models when a model hits quota.
- **Single-shot mode:** `role_scout/scorer.py` supports Google Gemini, Anthropic Claude, and local Ollama models if you want faster one-pass scoring or local inference.
- **Write gating:** Tools in `role_scout/tools.py` are read-only by default. Saving a high-scoring posting to disk requires `allow_writes=True`, sanitizes filenames against path traversal, and won't overwrite existing files.

**Evals (`evals/golden_cases.yaml`):**
- `role_scout/eval_harness.py` runs synthetic benchmark postings against either `agent` or `single_shot` mode and checks score bounds, constraint flags, and required gap patterns.
- Each eval case passes `exclude_companies` into `ToolContext` so the agent can't look up the target company in `APPLICATIONS.md` while still learning from the rest of your history.

## Setup

```bash
git clone https://github.com/Steven-K-Johns/role-scout.git
cd role-scout
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

(`pip install -e .` installs the `role-scout` CLI and runtime dependencies; `.[dev]` adds `pytest` and `ruff`.)

Run the offline test suite first (36 tests, no network or API keys needed):

```bash
pytest -v
```

Copy `.env.example` to `.env` and add an API key for whichever provider you want to use:

```bash
cp .env.example .env
# Set GEMINI_API_KEY, ANTHROPIC_API_KEY, or OLLAMA_HOST
```

`config.yaml` points to fictional sample files in `examples/` out of the box so you can try everything right away. For your own use, point the `paths:` block in `config.yaml` at your own `profile.md`, `resumes/`, and `APPLICATIONS.md` (keep personal files out of git or inside `data/`).

## Usage

Once installed, you can run commands directly with `role-scout` (e.g. `role-scout run --dry-run`) or via `python -m role_scout`.

Preview Stage 1 discovery and filters without making any LLM calls or DB writes:

```bash
role-scout run --dry-run
```

Run the full pipeline with the Stage 2 agent on a small batch:

```bash
role-scout run --agent --limit 5
```

Digests are written to `data/digests/YYYY-MM-DD.md`.

Other useful commands:

```bash
# Switch LLM providers on the fly
python -m role_scout run --provider ollama --model gemma3:12b --limit 5
python -m role_scout run --provider claude --limit 5

# Inspect a single local posting file with full tool-call trace (read-only)
python -m role_scout inspect path/to/posting.txt --company "Acme" --title "Senior Backend Engineer" --trace-out data/inspect_trace.jsonl

# Run the golden eval suite, save a JSON report, and export per-case traces to JSONL
python -m role_scout eval --mode agent --save-report --trace-out data/eval_traces.jsonl

# Check a company's ATS board slug before adding it to config.yaml
python -m role_scout discover-ats stripe

# View SQLite run stats and top matches
python -m role_scout stats
```

## MCP Server

`role_scout/mcp_server.py` wraps the same tools and SQLite queries as a local `stdio` MCP server, so you can ask Claude Desktop, Cursor, or another MCP client to check your latest digest, search application history, scan a company board, or score a pasted job description.

```json
{
  "mcpServers": {
    "role-scout": {
      "command": "/path/to/role-scout/.venv/bin/python",
      "args": ["-m", "role_scout.mcp_server"],
      "cwd": "/path/to/role-scout"
    }
  }
}
```

Exposed tools: `get_candidate_profile`, `search_application_history`, `list_saved_postings`, `get_role_scout_stats`, `list_scored_jobs`, `get_latest_digest`, `evaluate_job_posting`, `scan_company_board`.
Exposed resources: `role-scout://profile`, `role-scout://applications`.

## Daily Schedule (macOS)

If you want it to run automatically every morning via `launchd`:

1. Copy `com.example.rolescout.plist.template` to `~/Library/LaunchAgents/com.example.rolescout.plist`.
2. Replace `/path/to/role-scout` with your repo path.
3. Load it:
   ```bash
   launchctl load ~/Library/LaunchAgents/com.example.rolescout.plist
   ```

## Repo Layout

```text
pyproject.toml               # Package metadata, console script entry point, and ruff/pytest config
config.yaml                  # ATS boards, aggregators, regex filters, LLM & path settings
.env.example                 # API key template
requirements.txt             # Dependencies
role_scout/
  agent.py                   # ReAct tool-calling loop, retries, model fallback cascade
  cli.py                     # CLI entry point
  clustering.py              # Stage 1.5 role-family clustering & company round-robin
  db.py                      # SQLite storage and deduplication
  digest.py                  # Daily Markdown digest renderer
  eval_harness.py            # Golden eval runner and anti-leakage filtering
  filters.py                 # Title, location, and history filters
  mcp_server.py              # Local stdio MCP server
  models.py                  # Pydantic models and config loader
  notify.py                  # Optional macOS notifications
  scorer.py                  # Single-shot scorers (Gemini, Claude, Ollama)
  telemetry.py               # Optional fail-open telemetry hook
  tools.py                   # Write-gated pure-Python tools shared by agent & MCP
  fetchers/                  # Greenhouse, Lever, Ashby, Remotive, Himalayas clients
evals/golden_cases.yaml      # 8 synthetic benchmark cases
examples/                    # Sample profile, resumes, and APPLICATIONS.md
tests/                       # Offline pytest suite
```

## License

MIT. See [LICENSE](LICENSE).
