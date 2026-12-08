"""Unit tests for Markdown digest generation."""

from role_scout.digest import ScoredJob, render_digest_markdown
from role_scout.models import JobPosting, ScoreResult, ScoringConfig


def test_render_digest_groups_tiers_and_flags_on_call() -> None:
    strong_job = ScoredJob(
        job=JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="1",
            title="Senior Backend Engineer",
            location="Remote - US",
            url="https://example.com/1",
        ),
        result=ScoreResult(
            score=87,
            tier="strong",
            comp_range="$185k-$215k",
            location_remote="US Remote",
            on_call_flag=False,
            fit_summary="Great Python backend and data platform fit.",
            strengths=["Python & PostgreSQL", "Kafka pipelines"],
            gaps=["Frontend depth"],
            questions_to_ask=["Team size?"],
        ),
    )
    skip_job = ScoredJob(
        job=JobPosting(
            ats="greenhouse",
            company="Nimbus",
            external_id="2",
            title="Technical Support Engineer",
            location="Remote - US",
            url="https://example.com/2",
        ),
        result=ScoreResult(
            score=42,
            tier="skip",
            comp_range="$150k-$190k",
            location_remote="US Remote",
            on_call_flag=True,
            on_call_evidence="Weekend on-call rotation required",
            fit_summary="Queue-driven support with on-call rotation.",
            strengths=["SQL"],
            gaps=["On-call deal-breaker"],
            questions_to_ask=[],
        ),
    )

    md = render_digest_markdown(
        digest_date="2026-12-04",
        scored_jobs=[skip_job, strong_job],
        scoring_cfg=ScoringConfig(),
        companies_scanned=29,
        fetched_count=400,
        new_count=12,
        filtered_out_count=10,
        errors=[],
        provider="claude",
        model="claude-haiku-4-5",
    )

    assert "# Role Scout Digest — 2026-12-04" in md
    assert "1 strong (80+)" in md
    assert "### [87] Northwind — Senior Backend Engineer" in md
    assert "## Scored & Skipped (<65)" in md
    assert "| 42 | Nimbus |" in md
    assert "`claude` / `claude-haiku-4-5`" in md
