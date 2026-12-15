"""Unit tests for Markdown digest generation."""

from role_scout.digest import (
    PreviouslyScoredUpdate,
    ScoredJob,
    render_digest_markdown,
)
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


def test_render_digest_multi_opening_clusters_and_previous_updates() -> None:
    openings = [
        JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="1",
            title="Delivery Solutions Architect - Public Sector",
            location="United States",
            url="https://example.com/1",
        ),
        JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="2",
            title="Delivery Solutions Architect - Digital Native",
            location="United States (Remote)",
            url="https://example.com/2",
        ),
        JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="3",
            title="Delivery Solutions Architect - Financial Services",
            location="Remote - Texas",
            url="https://example.com/3",
        ),
    ]
    strong_cluster = ScoredJob(
        job=openings[1],
        display_title="Delivery Solutions Architect",
        openings=openings,
        result=ScoreResult(
            score=92,
            tier="strong",
            comp_range="$180k-$247.5k",
            location_remote="US Remote",
            fit_summary="Strong post-sale FDE / SA alignment.",
            strengths=["AWS advisory"],
            gaps=["Platform-specific depth"],
            questions_to_ask=["Travel cadence?"],
        ),
    )
    worth_openings = [
        JobPosting(
            ats="ashby",
            company="Nimbus",
            external_id="4",
            title="Enterprise Solutions Engineer, East",
            location="Remote - US",
            url="https://example.com/4",
        ),
        JobPosting(
            ats="ashby",
            company="Nimbus",
            external_id="5",
            title="Enterprise Solutions Engineer, West",
            location="Remote - US",
            url="https://example.com/5",
        ),
    ]
    worth_cluster = ScoredJob(
        job=worth_openings[0],
        display_title="Enterprise Solutions Engineer",
        openings=worth_openings,
        result=ScoreResult(
            score=74,
            tier="worth_a_look",
            comp_range="$165k-$200k",
            location_remote="US Remote",
            fit_summary="Good pre-sales fit.",
            gaps=["Heavy travel"],
        ),
    )
    skipped_openings = [
        JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="6",
            title="Manager, Field Engineering - Telco",
            location="United States",
            url="https://example.com/6",
        ),
        JobPosting(
            ats="greenhouse",
            company="Northwind",
            external_id="7",
            title="Manager, Field Engineering - Media",
            location="United States",
            url="https://example.com/7",
        ),
    ]
    skipped_cluster = ScoredJob(
        job=skipped_openings[0],
        display_title="Manager, Field Engineering",
        openings=skipped_openings,
        result=ScoreResult(
            score=45,
            tier="skip",
            location_remote="US",
            fit_summary="People management role.",
        ),
    )
    prev_update = PreviouslyScoredUpdate(
        company="Contoso",
        display_title="Solutions Architect",
        previous_score=92,
        previous_tier="strong",
        previous_digest_date="2026-12-11",
        previous_url="https://example.com/contoso-orig",
        new_openings=[
            JobPosting(
                ats="greenhouse",
                company="Contoso",
                external_id="8",
                title="Solutions Architect - South",
                location="Remote - US",
                url="https://example.com/8",
            )
        ],
    )

    md = render_digest_markdown(
        digest_date="2026-12-14",
        scored_jobs=[strong_cluster, worth_cluster, skipped_cluster],
        scoring_cfg=ScoringConfig(),
        companies_scanned=60,
        fetched_count=500,
        new_count=7,
        filtered_out_count=0,
        errors=[],
        provider="gemini-agent",
        model="gemini-2.5-flash",
        previously_scored_updates=[prev_update],
        grouped_count=5,
    )

    assert "### [92] Northwind — Delivery Solutions Architect (3 openings)" in md
    assert "- **Openings (3):**" in md
    assert "[Public Sector](https://example.com/1)" in md
    assert "[Digital Native](https://example.com/2)" in md
    assert "[Financial Services](https://example.com/3)" in md
    assert "### [74] Nimbus — Enterprise Solutions Engineer (2 openings)" in md
    assert "[East](https://example.com/4)" in md
    assert "[West](https://example.com/5)" in md
    assert "[Manager, Field Engineering](https://example.com/6) (2 openings)" in md
    assert "## New Openings for Previously Scored Roles" in md
    assert "### [92] Contoso — Solutions Architect (+1 new opening)" in md
    assert "[South](https://example.com/8)" in md
    assert "- **Sibling openings grouped into clusters:** 5" in md
