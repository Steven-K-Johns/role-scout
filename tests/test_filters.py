"""Unit tests for Stage 1 deterministic filters and APPLICATIONS.md deduplication."""

from pathlib import Path

from role_scout.filters import check_filter, parse_applications_md
from role_scout.models import FiltersConfig, JobPosting


def _sample_filters() -> FiltersConfig:
    return FiltersConfig(
        title_include=["backend engineer", "data platform", "platform engineer"],
        title_exclude=[r"\bintern\b", r"\bdirector\b"],
        location_include=["remote", r"\bus\b", "united states"],
        location_exclude=["london", "emea", "india"],
    )


def _make_job(**overrides: object) -> JobPosting:
    base = {
        "ats": "greenhouse",
        "company": "Acme",
        "external_id": "1",
        "title": "Senior Backend Engineer",
        "location": "Remote - US",
        "url": "https://boards.greenhouse.io/acme/jobs/1",
        "description_text": "Python and PostgreSQL",
    }
    base.update(overrides)
    return JobPosting(**base)


def test_keeps_matching_remote_us_role() -> None:
    keep, reason = check_filter(_make_job(), _sample_filters())
    assert keep is True
    assert reason is None


def test_drops_excluded_title() -> None:
    keep, reason = check_filter(
        _make_job(title="Director of Platform Engineering"),
        _sample_filters(),
    )
    assert keep is False
    assert reason is not None and reason.startswith("title_exclude:")


def test_drops_non_matching_title() -> None:
    keep, reason = check_filter(
        _make_job(title="Staff Product Designer"),
        _sample_filters(),
    )
    assert keep is False
    assert reason == "title_no_match"


def test_drops_non_us_location() -> None:
    keep, reason = check_filter(
        _make_job(location="London, UK"),
        _sample_filters(),
    )
    assert keep is False
    assert reason is not None and "location_" in reason


def test_deduplicates_against_applications_md(tmp_path: Path) -> None:
    apps_md = tmp_path / "APPLICATIONS.md"
    apps_md.write_text(
        """
| Company | Role | Date Applied | Posting |
|---|---|---|---|
| Northwind | Backend Engineer | 2026-11-09 | [Ashby](https://jobs.ashbyhq.com/Northwind/abc12345) |
""".strip(),
        encoding="utf-8",
    )
    tracked = parse_applications_md(apps_md)

    keep_by_url, reason_url = check_filter(
        _make_job(
            company="Northwind Inc",
            title="Backend Engineer - Platform",
            url="https://jobs.ashbyhq.com/northwind/abc12345/",
        ),
        _sample_filters(),
        tracked,
    )
    assert keep_by_url is False
    assert reason_url == "already_in_applications_url"

    keep_by_role, reason_role = check_filter(
        _make_job(
            company="Northwind",
            title="Backend Engineer",
            url="https://jobs.ashbyhq.com/northwind/new-id",
        ),
        _sample_filters(),
        tracked,
    )
    assert keep_by_role is False
    assert reason_role == "already_in_applications_role"
