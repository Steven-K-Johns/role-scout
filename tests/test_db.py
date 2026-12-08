"""Unit tests for SQLite persistence and deduplication."""

from pathlib import Path

from role_scout.db import JobDB
from role_scout.models import JobPosting, ScoreResult


def _job(ext_id: str = "100") -> JobPosting:
    return JobPosting(
        ats="ashby",
        company="Northwind",
        external_id=ext_id,
        title="Senior Backend Engineer",
        location="Remote - US",
        url=f"https://jobs.ashbyhq.com/northwind/{ext_id}",
        description_text="Python backend services and data pipelines.",
    )


def _score(val: int = 86) -> ScoreResult:
    return ScoreResult(
        score=val,
        tier="strong",
        comp_range="$180k-$210k",
        location_remote="US Remote",
        on_call_flag=False,
        on_call_evidence="",
        fit_summary="Strong match on Python backend and data platform work.",
        strengths=["Python", "PostgreSQL"],
        gaps=["Light frontend"],
        questions_to_ask=["Team size?"],
    )


def test_db_dedup_and_stats(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    with JobDB(db_path) as db:
        j1 = _job("100")
        j2 = _job("101")
        assert db.is_seen(j1) is False

        db.record_scored(j1, _score(88), "2026-12-04")
        db.record_filtered_out(j2, "title_no_match")

        assert db.is_seen(j1) is True
        assert db.is_seen(j2) is True

        db.record_run(
            started_at="2026-12-04T07:30:00Z",
            provider="claude",
            model="claude-haiku-4-5",
            companies_scanned=10,
            fetched_count=50,
            new_count=2,
            filtered_out_count=1,
            scored_count=1,
            strong_count=1,
            errors=[],
        )

        stats = db.get_stats()
        assert stats["total_seen"] == 2
        assert stats["scored"] == 1
        assert stats["filtered_out"] == 1
        assert stats["strong_80_plus"] == 1
        assert stats["runs"] == 1
        assert stats["top_jobs"][0]["score"] == 88
