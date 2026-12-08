"""Offline smoke tests for the Role Scout local MCP server."""

from __future__ import annotations

import asyncio
from pathlib import Path

import yaml

from role_scout.db import JobDB
from role_scout.mcp_server import create_mcp_server
from role_scout.models import JobPosting, ScoreResult


def _build_temp_config(tmp_path: Path) -> Path:
    profile = tmp_path / "profile.md"
    profile.write_text("# Profile\nNo on-call.\n", encoding="utf-8")

    resumes_dir = tmp_path / "resumes"
    resumes_dir.mkdir()
    resume = resumes_dir / "Candidate_Resume.md"
    resume.write_text("# Jordan Rivera\nPython & Data Platform\n", encoding="utf-8")

    apps = tmp_path / "APPLICATIONS.md"
    apps.write_text(
        "## Passed On\n"
        "| Company | Role | Why |\n"
        "|---|---|---|\n"
        "| Nimbus | Support Engineer | Mandatory on-call |\n",
        encoding="utf-8",
    )

    interesting = tmp_path / "Interesting Job Postings"
    interesting.mkdir()
    (interesting / "Bastion-Backend Engineer").write_text("saved", encoding="utf-8")

    digests = tmp_path / "digests"
    digests.mkdir()
    (digests / "2026-12-05.md").write_text("# Role Scout Digest — 2026-12-05\n\nAll good.\n", encoding="utf-8")

    db_path = tmp_path / "data" / "jobs.db"
    with JobDB(db_path) as db:
        db.record_scored(
            JobPosting(
                ats="greenhouse",
                company="Northwind",
                external_id="nw-1",
                title="Senior Backend Engineer",
                location="Remote - US",
                url="https://example.com/jobs/1",
            ),
            ScoreResult(
                score=86,
                tier="strong",
                comp_range="$190k-$220k",
                location_remote="Remote - US",
                on_call_flag=False,
                fit_summary="Great Python backend match.",
            ),
            digest_date="2026-12-05",
        )

    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "resume": str(resume),
            "resumes_dir": str(resumes_dir),
            "applications": str(apps),
            "profile": str(profile),
            "digest_dir": str(tmp_path / "digests"),
            "interesting_dir": str(interesting),
            "db": str(db_path),
        },
        "companies": [],
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    return cfg_path


def test_mcp_server_lists_tools_resources_and_executes(tmp_path: Path) -> None:
    cfg_path = _build_temp_config(tmp_path)
    server = create_mcp_server(cfg_path)

    async def _run() -> None:
        tools = await server.list_tools()
        tool_names = {t.name for t in tools}
        assert {
            "get_candidate_profile",
            "search_application_history",
            "list_saved_postings",
            "get_role_scout_stats",
            "list_scored_jobs",
            "get_latest_digest",
            "evaluate_job_posting",
            "scan_company_board",
        }.issubset(tool_names)

        resources = await server.list_resources()
        resource_uris = {str(r.uri) for r in resources}
        assert "role-scout://profile" in resource_uris
        assert "role-scout://applications" in resource_uris

        # Call tools through the MCPServer interface
        hist_res = await server.call_tool("search_application_history", {"stage": "passed_on"})
        assert "Nimbus" in str(hist_res)

        jobs_res = await server.call_tool("list_scored_jobs", {"min_score": 80})
        assert "Northwind" in str(jobs_res)

        saved_res = await server.call_tool("list_saved_postings", {})
        assert "Bastion-Backend Engineer" in str(saved_res)

        digest_res = await server.call_tool("get_latest_digest", {})
        assert "2026-12-05" in str(digest_res)
        assert "Role Scout Digest" in str(digest_res)

    asyncio.run(_run())
