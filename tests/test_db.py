"""Unit tests for SQLite persistence and deduplication."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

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


def test_db_cluster_migration_grouped_and_recent_lookup(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Seed a legacy DB without cluster_key column
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE jobs (
            ats TEXT NOT NULL,
            company TEXT NOT NULL,
            external_id TEXT NOT NULL,
            title TEXT NOT NULL,
            location TEXT NOT NULL,
            url TEXT NOT NULL,
            department TEXT,
            posted_at TEXT,
            first_seen_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            status TEXT NOT NULL,
            filter_reason TEXT,
            score INTEGER,
            tier TEXT,
            score_json TEXT,
            digest_date TEXT,
            PRIMARY KEY (ats, company, external_id)
        );
        """
    )
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    legacy_score = _score(79).model_dump_json()
    conn.execute(
        """
        INSERT INTO jobs (
            ats, company, external_id, title, location, url,
            first_seen_at, last_seen_at, status, score, tier, score_json, digest_date
        ) VALUES ('greenhouse', 'Northwind', 'old1', 'Solutions Architect - Retail',
                  'United States', 'https://example.com/old1', ?, ?, 'scored', 79, 'worth_a_look', ?, '2026-10-01')
        """,
        (old_ts, old_ts, legacy_score),
    )
    conn.commit()
    conn.close()

    with JobDB(db_path) as db:
        updated = db.backfill_cluster_keys()
        assert updated == 1
        # Outside 30-day window -> None
        assert db.find_recent_scored_cluster("northwind::solutions architect", within_days=30) is None

        rep = JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="dsa1",
            title="Delivery Solutions Architect - Digital Native",
            location="United States (Remote)",
            url="https://example.com/dsa1",
        )
        sib = JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="dsa2",
            title="Delivery Solutions Architect - Financial Services",
            location="Remote - Texas",
            url="https://example.com/dsa2",
        )
        cluster_key = "northwind::delivery solutions architect"
        db.record_scored(rep, _score(92), "2026-12-14", cluster_key=cluster_key)
        db.record_grouped(sib, cluster_key=cluster_key, result=_score(92), digest_date="2026-12-14")

        assert db.is_seen(sib) is True
        # Grouped siblings do not inflate scored stats
        assert db.get_stats()["scored"] == 2
        recent = db.find_recent_scored_cluster(cluster_key, within_days=30)
        assert recent is not None
        assert recent["score"] == 92
        assert recent["url"] == "https://example.com/dsa1"
