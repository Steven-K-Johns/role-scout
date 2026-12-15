"""Local MCP server exposing Role Scout tools and resources over stdio.

Notice how thin this module is: all business logic lives in `tools.py`, `db.py`,
`fetchers/`, `filters.py`, and `agent.py`. This server simply wraps those shared
primitives using the official `mcp` Python SDK (`MCPServer`).

Run locally:
    python -m role_scout.mcp_server
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from role_scout.agent import JobEvaluationAgent
from role_scout.db import JobDB
from role_scout.fetchers import fetch_all_companies
from role_scout.filters import check_filter, parse_applications_md
from role_scout.models import CompanyTarget, JobPosting, load_config
from role_scout.tools import ToolContext
from role_scout.tools import get_candidate_profile as _get_candidate_profile
from role_scout.tools import list_saved_postings as _list_saved_postings
from role_scout.tools import search_application_history as _search_application_history

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def create_mcp_server(config_path: Path | None = None) -> MCPServer:
    """Create and configure the Role Scout MCPServer instance."""
    resolved_cfg_path = (
        config_path
        or Path(os.environ.get("ROLE_SCOUT_CONFIG", str(DEFAULT_CONFIG)))
    ).resolve()
    load_dotenv(resolved_cfg_path.parent / ".env")

    server = MCPServer(
        name="role-scout",
        instructions=(
            "Job-discovery and agentic evaluation MCP server. "
            "Use these tools to inspect application history, query scored ATS postings, "
            "scan company boards with Stage 1 deterministic filters, or run the Stage 2 "
            "Gemini evaluation agent on a pasted job description."
        ),
    )

    def _load() -> tuple[Any, ToolContext]:
        cfg = load_config(resolved_cfg_path)
        return cfg, ToolContext.from_config(cfg, allow_writes=False)

    # --- MCP Resources (read-only context files) ---

    @server.resource("role-scout://profile")
    def profile_resource() -> str:
        """Candidate profile, hard deal-breakers, strengths, gaps, and scoring rubric."""
        cfg, _ = _load()
        return cfg.paths.profile.read_text(encoding="utf-8")

    @server.resource("role-scout://applications")
    def applications_resource() -> str:
        """Full APPLICATIONS.md tracker (Interested, Applied, Passed On, Rejected)."""
        cfg, _ = _load()
        return cfg.paths.applications.read_text(encoding="utf-8")

    # --- MCP Tools (interactive actions & queries) ---

    @server.tool()
    def get_candidate_profile() -> dict[str, Any]:
        """Return profile.md with target roles, deal-breakers, strengths, gaps, and rubric."""
        _, ctx = _load()
        return _get_candidate_profile(ctx)

    @server.tool()
    def search_application_history(query: str = "", stage: str = "all") -> dict[str, Any]:
        """Search APPLICATIONS.md across stages ('all', 'interested', 'applied', 'passed_on', 'rejected')."""
        _, ctx = _load()
        return _search_application_history(ctx, query=query, stage=stage)

    @server.tool()
    def list_saved_postings() -> dict[str, Any]:
        """List job posting files already saved in Interesting Job Postings/."""
        _, ctx = _load()
        return _list_saved_postings(ctx)

    @server.tool()
    def get_role_scout_stats() -> dict[str, Any]:
        """Return aggregate SQLite stats (runs, seen, filtered, scored, top 10 roles)."""
        cfg, _ = _load()
        with JobDB(cfg.paths.db) as db:
            return db.get_stats()

    @server.tool()
    def list_scored_jobs(min_score: int = 0, limit: int = 20) -> dict[str, Any]:
        """List scored ATS postings from SQLite filtered by minimum score."""
        cfg, _ = _load()
        with JobDB(cfg.paths.db) as db:
            jobs = db.list_scored_jobs(min_score=min_score, limit=limit)
        return {"count": len(jobs), "min_score": min_score, "jobs": jobs}

    @server.tool()
    def get_latest_digest(digest_date: str = "") -> dict[str, Any]:
        """Return the Markdown content of today's/latest daily digest (or a specific YYYY-MM-DD date)."""
        cfg, _ = _load()
        digest_dir = cfg.paths.digest_dir
        if not digest_dir.exists():
            return {"found": False, "error": f"Digest directory does not exist: {digest_dir}"}

        available = sorted(p.stem for p in digest_dir.glob("*.md"))
        if not available:
            return {"found": False, "available_dates": [], "error": "No digest files found yet."}

        if digest_date.strip():
            target = digest_dir / f"{digest_date.strip()}.md"
            if not target.exists():
                return {
                    "found": False,
                    "requested_date": digest_date.strip(),
                    "available_dates": available[-10:],
                    "error": f"No digest found for {digest_date.strip()}.",
                }
        else:
            target = digest_dir / f"{available[-1]}.md"

        return {
            "found": True,
            "date": target.stem,
            "path": str(target),
            "available_dates": available[-10:],
            "markdown": target.read_text(encoding="utf-8"),
        }

    @server.tool()
    def evaluate_job_posting(
        company: str,
        title: str,
        description: str,
        url: str = "",
        location: str = "",
        allow_save: bool = False,
    ) -> dict[str, Any]:
        """Run the Stage 2 Gemini tool-using agent on a job posting and return score + trace."""
        cfg = load_config(resolved_cfg_path)
        ctx = ToolContext.from_config(cfg, allow_writes=allow_save)
        agent = JobEvaluationAgent(
            tool_ctx=ctx,
            model=cfg.llm.model,
            fallback_model=cfg.llm.fallback_model,
            max_steps=cfg.llm.agent_max_steps,
        )
        job = JobPosting(
            ats="greenhouse",
            company=company,
            external_id=f"mcp:{company.lower()}:{title.lower()[:40]}",
            title=title,
            location=location,
            url=url or "mcp://ad-hoc",
            description_text=description,
        )
        run = agent.evaluate_with_trace(job)
        return {
            "result": run.result.model_dump(),
            "trace": run.trace.model_dump(),
        }

    @server.tool()
    def scan_company_board(
        ats: Literal["greenhouse", "lever", "ashby"],
        slug: str,
        company_name: str = "",
    ) -> dict[str, Any]:
        """Run Stage 1 deterministic fetch + filter on a single public ATS board (read-only)."""
        cfg = load_config(resolved_cfg_path)
        target = CompanyTarget(name=company_name or slug, ats=ats, slug=slug)
        fetch_res = fetch_all_companies([target])
        tracked = parse_applications_md(cfg.paths.applications)

        kept = []
        dropped = 0
        for job in fetch_res.postings:
            keep, _ = check_filter(job, cfg.filters, tracked)
            if keep:
                kept.append(
                    {
                        "external_id": job.external_id,
                        "company": job.company,
                        "title": job.title,
                        "location": job.location,
                        "url": job.url,
                    }
                )
            else:
                dropped += 1

        return {
            "company": target.name,
            "ats": ats,
            "slug": slug,
            "total_fetched": len(fetch_res.postings),
            "kept_count": len(kept),
            "dropped_count": dropped,
            "errors": fetch_res.errors,
            "candidates": kept[:25],
        }

    return server


def main() -> None:
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
