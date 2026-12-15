"""SQLite persistence for seen jobs, scores, and run history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from role_scout.clustering import make_cluster_key, normalize_role_title
from role_scout.models import JobPosting, ScoreResult

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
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
    status TEXT NOT NULL,            -- 'filtered_out' | 'scored' | 'grouped' | 'error'
    filter_reason TEXT,
    score INTEGER,
    tier TEXT,
    score_json TEXT,
    digest_date TEXT,
    cluster_key TEXT,
    PRIMARY KEY (ats, company, external_id)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    companies_scanned INTEGER NOT NULL,
    fetched_count INTEGER NOT NULL,
    new_count INTEGER NOT NULL,
    filtered_out_count INTEGER NOT NULL,
    scored_count INTEGER NOT NULL,
    strong_count INTEGER NOT NULL,
    errors_json TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA_SQL)
        self._ensure_migrations()
        self.conn.commit()

    def _ensure_migrations(self) -> None:
        cols = {
            row["name"]
            for row in self.conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        if "cluster_key" not in cols:
            self.conn.execute("ALTER TABLE jobs ADD COLUMN cluster_key TEXT")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_jobs_cluster_key ON jobs (cluster_key)"
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> JobDB:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def is_seen(self, job: JobPosting) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM jobs WHERE ats = ? AND company = ? AND external_id = ?",
            (job.ats, job.company, job.external_id),
        ).fetchone()
        return row is not None

    def touch_seen(self, job: JobPosting) -> None:
        self.conn.execute(
            "UPDATE jobs SET last_seen_at = ? WHERE ats = ? AND company = ? AND external_id = ?",
            (_utc_now(), job.ats, job.company, job.external_id),
        )
        self.conn.commit()

    def record_filtered_out(self, job: JobPosting, reason: str) -> None:
        now = _utc_now()
        self.conn.execute(
            """
            INSERT OR IGNORE INTO jobs (
                ats, company, external_id, title, location, url, department, posted_at,
                first_seen_at, last_seen_at, status, filter_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'filtered_out', ?)
            """,
            (
                job.ats,
                job.company,
                job.external_id,
                job.title,
                job.location,
                job.url,
                job.department,
                job.posted_at,
                now,
                now,
                reason,
            ),
        )
        self.conn.commit()

    def record_scored(
        self,
        job: JobPosting,
        result: ScoreResult,
        digest_date: str,
        *,
        cluster_key: str | None = None,
    ) -> None:
        now = _utc_now()
        resolved_cluster_key = cluster_key or make_cluster_key(
            job.company, normalize_role_title(job.title)[0]
        )
        self.conn.execute(
            """
            INSERT INTO jobs (
                ats, company, external_id, title, location, url, department, posted_at,
                first_seen_at, last_seen_at, status, score, tier, score_json, digest_date,
                cluster_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'scored', ?, ?, ?, ?, ?)
            ON CONFLICT(ats, company, external_id) DO UPDATE SET
                last_seen_at = excluded.last_seen_at,
                status = 'scored',
                score = excluded.score,
                tier = excluded.tier,
                score_json = excluded.score_json,
                digest_date = excluded.digest_date,
                cluster_key = COALESCE(excluded.cluster_key, jobs.cluster_key)
            """,
            (
                job.ats,
                job.company,
                job.external_id,
                job.title,
                job.location,
                job.url,
                job.department,
                job.posted_at,
                now,
                now,
                result.score,
                result.tier,
                result.model_dump_json(),
                digest_date,
                resolved_cluster_key,
            ),
        )
        self.conn.commit()

    def record_grouped(
        self,
        job: JobPosting,
        *,
        cluster_key: str,
        result: ScoreResult,
        digest_date: str,
    ) -> None:
        """Record a sibling posting grouped under an evaluated role cluster."""
        now = _utc_now()
        self.conn.execute(
            """
            INSERT INTO jobs (
                ats, company, external_id, title, location, url, department, posted_at,
                first_seen_at, last_seen_at, status, score, tier, digest_date, cluster_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'grouped', ?, ?, ?, ?)
            ON CONFLICT(ats, company, external_id) DO UPDATE SET
                last_seen_at = excluded.last_seen_at,
                status = 'grouped',
                score = excluded.score,
                tier = excluded.tier,
                digest_date = excluded.digest_date,
                cluster_key = excluded.cluster_key
            """,
            (
                job.ats,
                job.company,
                job.external_id,
                job.title,
                job.location,
                job.url,
                job.department,
                job.posted_at,
                now,
                now,
                result.score,
                result.tier,
                digest_date,
                cluster_key,
            ),
        )
        self.conn.commit()

    def backfill_cluster_keys(self) -> int:
        """Populate missing cluster_key values for existing scored rows."""
        rows = self.conn.execute(
            """
            SELECT ats, company, external_id, title
            FROM jobs
            WHERE status = 'scored' AND cluster_key IS NULL
            """
        ).fetchall()
        if not rows:
            return 0
        updates = [
            (
                make_cluster_key(row["company"], normalize_role_title(row["title"])[0]),
                row["ats"],
                row["company"],
                row["external_id"],
            )
            for row in rows
        ]
        self.conn.executemany(
            "UPDATE jobs SET cluster_key = ? WHERE ats = ? AND company = ? AND external_id = ?",
            updates,
        )
        self.conn.commit()
        return len(updates)

    def find_recent_scored_cluster(
        self,
        cluster_key: str,
        *,
        within_days: int = 30,
    ) -> dict | None:
        """Return the most recent scored cluster row within ``within_days``, or None."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=within_days)).isoformat()
        row = self.conn.execute(
            """
            SELECT title, url, score, tier, digest_date, score_json
            FROM jobs
            WHERE status = 'scored'
              AND cluster_key = ?
              AND first_seen_at >= ?
            ORDER BY last_seen_at DESC, first_seen_at DESC
            LIMIT 1
            """,
            (cluster_key, cutoff),
        ).fetchone()
        if row is None or not row["score_json"]:
            return None
        try:
            parsed = ScoreResult.model_validate_json(row["score_json"])
        except Exception:  # noqa: BLE001
            return None
        return {
            "title": row["title"],
            "url": row["url"],
            "score": row["score"],
            "tier": row["tier"],
            "digest_date": row["digest_date"],
            "result": parsed,
        }

    def record_run(
        self,
        *,
        started_at: str,
        provider: str,
        model: str,
        companies_scanned: int,
        fetched_count: int,
        new_count: int,
        filtered_out_count: int,
        scored_count: int,
        strong_count: int,
        errors: list[str],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO runs (
                started_at, finished_at, provider, model, companies_scanned,
                fetched_count, new_count, filtered_out_count, scored_count,
                strong_count, errors_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                started_at,
                _utc_now(),
                provider,
                model,
                companies_scanned,
                fetched_count,
                new_count,
                filtered_out_count,
                scored_count,
                strong_count,
                json.dumps(errors),
            ),
        )
        self.conn.commit()

    def get_stats(self) -> dict:
        total = self.conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        scored = self.conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'scored'").fetchone()[0]
        filtered = self.conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'filtered_out'"
        ).fetchone()[0]
        strong = self.conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'scored' AND score >= 80"
        ).fetchone()[0]
        top_rows = self.conn.execute(
            """
            SELECT company, title, score, tier, url, digest_date
            FROM jobs
            WHERE status = 'scored'
            ORDER BY score DESC, first_seen_at DESC
            LIMIT 10
            """
        ).fetchall()
        runs = self.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        return {
            "total_seen": total,
            "scored": scored,
            "filtered_out": filtered,
            "strong_80_plus": strong,
            "runs": runs,
            "top_jobs": [dict(r) for r in top_rows],
        }

    def list_scored_jobs(self, *, min_score: int = 0, limit: int = 20) -> list[dict]:
        """Return scored jobs filtered by minimum score, newest/highest first."""
        rows = self.conn.execute(
            """
            SELECT ats, company, external_id, title, location, url, score, tier, digest_date, score_json
            FROM jobs
            WHERE status = 'scored' AND score >= ?
            ORDER BY score DESC, last_seen_at DESC
            LIMIT ?
            """,
            (min_score, max(1, min(limit, 100))),
        ).fetchall()
        out: list[dict] = []
        for r in rows:
            item = dict(r)
            raw_json = item.pop("score_json", None)
            if raw_json:
                try:
                    parsed = json.loads(raw_json)
                    item["comp_range"] = parsed.get("comp_range", "Not listed")
                    item["on_call_flag"] = parsed.get("on_call_flag", False)
                    item["fit_summary"] = parsed.get("fit_summary", "")
                except json.JSONDecodeError:
                    pass
            out.append(item)
        return out
