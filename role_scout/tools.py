"""Pure Python domain tools shared by the Stage 2 Gemini agent and the MCP server.

Keeping tools decoupled from any specific LLM SDK or transport (Gemini Function
Calling vs. MCP) makes them easy to unit-test offline and reuse everywhere.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from role_scout.models import AppConfig

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

STAGE_MAP = {
    "interested": "interested",
    "applied": "applied",
    "passed on": "passed_on",
    "rejected": "rejected",
}


@dataclass
class ToolContext:
    """Resolved workspace paths and safety flags injected into every tool call."""

    profile_path: Path
    resume_path: Path
    resumes_dir: Path
    applications_path: Path
    interesting_dir: Path
    allow_writes: bool = False
    strong_threshold: int = 80
    exclude_companies: frozenset[str] = frozenset()

    @classmethod
    def from_config(
        cls,
        cfg: AppConfig,
        *,
        allow_writes: bool = False,
        exclude_companies: set[str] | frozenset[str] | None = None,
    ) -> ToolContext:
        resumes_dir = cfg.paths.resumes_dir or cfg.paths.resume.parent
        interesting_dir = cfg.paths.interesting_dir or (
            cfg.paths.applications.parent / "Interesting Job Postings"
        )
        excluded = frozenset(c.strip().lower() for c in (exclude_companies or ()) if c.strip())
        return cls(
            profile_path=cfg.paths.profile,
            resume_path=cfg.paths.resume,
            resumes_dir=resumes_dir,
            applications_path=cfg.paths.applications,
            interesting_dir=interesting_dir,
            allow_writes=allow_writes,
            strong_threshold=cfg.scoring.strong_threshold,
            exclude_companies=excluded,
        )


def _normalize_stage_heading(heading: str) -> str | None:
    lowered = heading.strip().lower()
    for prefix, stage_key in STAGE_MAP.items():
        if lowered.startswith(prefix):
            return stage_key
    return None


def parse_application_records(path: Path) -> list[dict[str, str]]:
    """Parse APPLICATIONS.md tables into structured records preserving stage and notes."""
    if not path.exists():
        return []

    records: list[dict[str, str]] = []
    current_stage: str | None = None
    headers: list[str] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("## "):
            current_stage = _normalize_stage_heading(line[3:])
            headers = []
            continue

        if not current_stage or not line.startswith("|"):
            continue

        # Separator row (|---|---|...)
        if re.fullmatch(r"\|[\s:\-|]+\|", line):
            continue

        cells = [c.strip() for c in line.strip("|").split("|")]
        if not headers:
            headers = [re.sub(r"\s+", "_", h.lower().replace("/", "_")).strip("_") for h in cells]
            continue

        if len(cells) < 2 or not cells[0]:
            continue

        row: dict[str, str] = {"stage": current_stage}
        for idx, header in enumerate(headers):
            row[header] = cells[idx] if idx < len(cells) else ""
        records.append(row)

    return records


def get_candidate_profile(ctx: ToolContext) -> dict[str, Any]:
    """Return the candidate's preferences, deal-breakers, strengths, gaps, and rubric."""
    if not ctx.profile_path.exists():
        return {"error": f"Profile file not found: {ctx.profile_path}"}
    return {
        "source": ctx.profile_path.name,
        "content": ctx.profile_path.read_text(encoding="utf-8").strip(),
    }


def get_resume(ctx: ToolContext, variant: str = "default") -> dict[str, Any]:
    """Return the candidate's default resume or a named markdown variant from resumes/."""
    available = (
        sorted(p.stem for p in ctx.resumes_dir.glob("*.md"))
        if ctx.resumes_dir.exists()
        else []
    )

    if not variant or variant.strip().lower() == "default":
        target = ctx.resume_path
    else:
        needle = variant.strip().lower()
        target = ctx.resume_path
        matched = False
        if ctx.resumes_dir.exists():
            for md_file in sorted(ctx.resumes_dir.glob("*.md")):
                if needle == md_file.stem.lower() or needle in md_file.stem.lower():
                    target = md_file
                    matched = True
                    break
        if not matched:
            return {
                "error": f"Resume variant '{variant}' not found.",
                "available_variants": available,
            }

    if not target.exists():
        return {"error": f"Resume file not found: {target}", "available_variants": available}

    return {
        "variant": target.stem,
        "available_variants": available,
        "content": target.read_text(encoding="utf-8").strip(),
    }


def search_application_history(
    ctx: ToolContext,
    query: str = "",
    stage: str = "all",
) -> dict[str, Any]:
    """Search APPLICATIONS.md across stages (interested, applied, passed_on, rejected, or all)."""
    records = parse_application_records(ctx.applications_path)

    # Anti-leakage filter (used during evals so the agent cannot peek at notes for the test case itself).
    if ctx.exclude_companies:
        records = [
            r
            for r in records
            if not any(ex in r.get("company", "").lower() for ex in ctx.exclude_companies)
        ]

    norm_stage = stage.strip().lower().replace(" ", "_") if stage else "all"
    if norm_stage and norm_stage != "all":
        records = [r for r in records if r.get("stage") == norm_stage]

    q = query.strip().lower()
    if q:
        terms = [t for t in re.split(r"\s+", q) if t]
        filtered = []
        for rec in records:
            blob = " ".join(rec.values()).lower()
            if any(term in blob for term in terms):
                filtered.append(rec)
        records = filtered

    return {
        "stage_filter": norm_stage,
        "query": query,
        "count": len(records),
        "records": records,
    }


def list_saved_postings(ctx: ToolContext) -> dict[str, Any]:
    """List filenames already saved in Interesting Job Postings/."""
    if not ctx.interesting_dir.exists():
        return {"count": 0, "files": []}
    files = sorted(
        p.name
        for p in ctx.interesting_dir.iterdir()
        if p.is_file() and not p.name.startswith(".")
    )
    return {"count": len(files), "files": files}


def sanitize_posting_filename(raw_name: str) -> str:
    """Sanitize a proposed filename to prevent path traversal or odd characters."""
    base = Path(raw_name).name.strip()
    cleaned = SAFE_FILENAME_RE.sub("-", base).strip("-.")
    if not cleaned:
        cleaned = "Saved-Job-Posting"
    return cleaned[:120]


def save_interesting_posting(
    ctx: ToolContext,
    filename: str,
    company: str,
    title: str,
    url: str,
    summary_header: str,
    job_description: str,
) -> dict[str, Any]:
    """Save a strong-match job posting into Interesting Job Postings/ (write-gated)."""
    if not ctx.allow_writes:
        return {
            "saved": False,
            "reason": "read_only_mode",
            "message": "Saving is disabled in read-only mode (dry-run or eval).",
        }

    safe_name = sanitize_posting_filename(filename)
    ctx.interesting_dir.mkdir(parents=True, exist_ok=True)
    target = (ctx.interesting_dir / safe_name).resolve()

    # Defense-in-depth: guarantee the target stays inside interesting_dir.
    if target.parent != ctx.interesting_dir.resolve():
        return {"saved": False, "reason": "invalid_path", "message": "Refused path outside target dir."}

    if target.exists():
        return {
            "saved": False,
            "reason": "already_exists",
            "path": str(target),
            "message": f"File '{safe_name}' already exists; not overwriting.",
        }

    content = (
        f"{company} — {title}\n"
        f"URL: {url}\n"
        f"{summary_header.strip()}\n\n"
        f"{job_description.strip()}\n"
    )
    target.write_text(content, encoding="utf-8")
    return {"saved": True, "path": str(target), "filename": safe_name}


TOOL_DISPATCH = {
    "get_candidate_profile": get_candidate_profile,
    "get_resume": get_resume,
    "search_application_history": search_application_history,
    "list_saved_postings": list_saved_postings,
    "save_interesting_posting": save_interesting_posting,
}


def execute_tool(ctx: ToolContext, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Dispatch a tool call by name with graceful error handling."""
    fn = TOOL_DISPATCH.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}", "available_tools": sorted(TOOL_DISPATCH)}
    try:
        return fn(ctx, **(args or {}))
    except TypeError as exc:
        return {"error": f"Invalid arguments for {name}: {exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Tool {name} failed: {exc}"}
