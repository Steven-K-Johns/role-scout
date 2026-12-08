"""Unit tests for pure-Python domain tools in role_scout.tools."""

from __future__ import annotations

from pathlib import Path

from role_scout.tools import (
    ToolContext,
    execute_tool,
    get_candidate_profile,
    get_resume,
    list_saved_postings,
    parse_application_records,
    sanitize_posting_filename,
    save_interesting_posting,
    search_application_history,
)

SAMPLE_APPLICATIONS = """# Job Applications Tracker

## Interested (not applied yet)

| Company | Role | Date Added | Notes |
|---|---|---|---|
| Northwind | Data Platform Engineer | 2026-11-13 | Remote, $180k-$215k, strong Python/Kafka fit |

## Passed On

| Company | Role | Date Reviewed | Why | Revisit? |
|---|---|---|---|---|
| Nimbus | Senior Support Engineer | 2026-11-17 | Posting includes on-call rotation and queue-driven support. | Maybe |
| Summit | Senior Backend Engineer | 2026-11-11 | Required 3 days/week on-site attendance. | No |

## Rejected

| Company | Role | Stage Reached | Notes / Feedback |
|---|---|---|---|
| Contoso | Staff Systems Engineer | Technical interview | Required production Rust kernel experience. |
"""


def _make_ctx(tmp_path: Path, *, allow_writes: bool = False) -> ToolContext:
    profile = tmp_path / "profile.md"
    profile.write_text("# Profile\nNo on-call rotations.\n", encoding="utf-8")

    resumes_dir = tmp_path / "resumes"
    resumes_dir.mkdir(exist_ok=True)
    default_resume = resumes_dir / "Candidate_Resume.md"
    default_resume.write_text("# Jordan Rivera\n8+ years Python\n", encoding="utf-8")
    (resumes_dir / "Candidate_Resume_DataPlatform.md").write_text("# Jordan Rivera Data Platform\n", encoding="utf-8")

    apps = tmp_path / "APPLICATIONS.md"
    apps.write_text(SAMPLE_APPLICATIONS, encoding="utf-8")

    interesting = tmp_path / "Interesting Job Postings"
    interesting.mkdir(exist_ok=True)
    (interesting / "Northwind-Backend").write_text("existing posting", encoding="utf-8")

    return ToolContext(
        profile_path=profile,
        resume_path=default_resume,
        resumes_dir=resumes_dir,
        applications_path=apps,
        interesting_dir=interesting,
        allow_writes=allow_writes,
    )


def test_parse_and_search_application_history(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    records = parse_application_records(ctx.applications_path)
    assert len(records) == 4
    assert {r["stage"] for r in records} == {"interested", "passed_on", "rejected"}

    passed = search_application_history(ctx, stage="passed_on")
    assert passed["count"] == 2
    assert {r["company"] for r in passed["records"]} == {"Nimbus", "Summit"}

    on_call = search_application_history(ctx, query="on-call", stage="passed_on")
    assert on_call["count"] == 1
    assert on_call["records"][0]["company"] == "Nimbus"


def test_profile_and_resume_variants(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    prof = get_candidate_profile(ctx)
    assert "No on-call" in prof["content"]

    res_default = get_resume(ctx, "default")
    assert res_default["variant"] == "Candidate_Resume"
    assert "Candidate_Resume_DataPlatform" in res_default["available_variants"]

    res_dp = get_resume(ctx, "DataPlatform")
    assert res_dp["variant"] == "Candidate_Resume_DataPlatform"

    res_missing = get_resume(ctx, "nonexistent")
    assert "error" in res_missing


def test_list_and_save_interesting_posting_write_gate(tmp_path: Path) -> None:
    # Read-only by default
    ro_ctx = _make_ctx(tmp_path, allow_writes=False)
    listed = list_saved_postings(ro_ctx)
    assert listed["files"] == ["Northwind-Backend"]

    blocked = save_interesting_posting(
        ro_ctx,
        filename="Acme-FDE",
        company="Acme",
        title="FDE",
        url="https://example.com/1",
        summary_header="Remote, $200k",
        job_description="Full JD text",
    )
    assert blocked["saved"] is False
    assert blocked["reason"] == "read_only_mode"
    assert not (ro_ctx.interesting_dir / "Acme-FDE").exists()

    # Writes enabled
    rw_ctx = _make_ctx(tmp_path, allow_writes=True)
    ok = save_interesting_posting(
        rw_ctx,
        filename="../../Acme Cloud FDE!",
        company="Acme",
        title="Cloud FDE",
        url="https://example.com/1",
        summary_header="Remote, $200k",
        job_description="Full JD text",
    )
    assert ok["saved"] is True
    assert ok["filename"] == "Acme-Cloud-FDE"
    assert (rw_ctx.interesting_dir / "Acme-Cloud-FDE").exists()

    # Refuses overwrite
    dup = save_interesting_posting(
        rw_ctx,
        filename="Acme-Cloud-FDE",
        company="Acme",
        title="Cloud FDE",
        url="https://example.com/1",
        summary_header="Remote, $200k",
        job_description="Full JD text",
    )
    assert dup["saved"] is False
    assert dup["reason"] == "already_exists"


def test_sanitize_and_unknown_tool(tmp_path: Path) -> None:
    assert sanitize_posting_filename("../foo/bar baz?.txt") == "bar-baz-.txt"
    ctx = _make_ctx(tmp_path)
    res = execute_tool(ctx, "does_not_exist", {})
    assert "error" in res
