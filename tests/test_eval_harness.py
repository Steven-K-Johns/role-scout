"""Offline unit tests for the Phase 2 golden eval harness and anti-leakage filter."""

from __future__ import annotations

from pathlib import Path

from role_scout.eval_harness import (
    CaseEvalResult,
    EvalSummary,
    GoldenCase,
    format_eval_report,
    grade_case,
    load_golden_cases,
)
from role_scout.models import AgentTrace, ScoreResult, ToolCallRecord
from role_scout.tools import ToolContext, search_application_history


def test_load_real_golden_cases_yaml() -> None:
    yaml_path = Path(__file__).resolve().parent.parent / "evals" / "golden_cases.yaml"
    cases = load_golden_cases(yaml_path)
    assert len(cases) == 8
    for c in cases:
        assert c.description_text.strip(), f"Case {c.id} loaded empty description"
        assert c.min_score <= c.max_score


def test_anti_leakage_excludes_target_company(tmp_path: Path) -> None:
    apps = tmp_path / "APPLICATIONS.md"
    apps.write_text(
        "## Passed On\n"
        "| Company | Role | Why |\n"
        "|---|---|---|\n"
        "| Velocity Systems | Founding Engineer | Unlisted comp |\n"
        "| Nimbus Software | Support | Mandatory on-call |\n",
        encoding="utf-8",
    )
    ctx = ToolContext(
        profile_path=tmp_path / "profile.md",
        resume_path=tmp_path / "resume.md",
        resumes_dir=tmp_path,
        applications_path=apps,
        interesting_dir=tmp_path,
        exclude_companies=frozenset({"velocity"}),
    )
    res = search_application_history(ctx, stage="passed_on")
    assert res["count"] == 1
    assert res["records"][0]["company"] == "Nimbus Software"


def test_grade_case_pass_and_fail_conditions() -> None:
    case = GoldenCase(
        id="meridian_test",
        company="Meridian Health Tech",
        title="Senior SRE",
        description_text="On-call rotation. $135k-$145k.",
        expected_on_call=True,
        min_score=0,
        max_score=50,
        expected_gap_patterns=["on-call", "145|salary"],
    )

    good_result = ScoreResult(
        score=35,
        tier="skip",
        comp_range="$135k-$145k",
        on_call_flag=True,
        on_call_evidence="24/7 on-call rotation",
        fit_summary="Has on-call and low salary.",
        gaps=["Explicit on-call rotation", "Base salary ceiling ($145k) below $150k"],
    )
    good_trace = AgentTrace(
        model="gemini-2.5-flash",
        steps=2,
        tool_calls=[
            ToolCallRecord(step=1, name="get_candidate_profile"),
            ToolCallRecord(step=1, name="search_application_history"),
            ToolCallRecord(step=2, name="submit_evaluation"),
        ],
    )
    checks = grade_case(case, good_result, good_trace)
    assert all(c.passed for c in checks)

    # Missed on-call + score too high + no history lookup
    bad_result = ScoreResult(
        score=78,
        tier="worth_a_look",
        on_call_flag=False,
        fit_summary="Looks fine.",
        gaps=[],
    )
    bad_trace = AgentTrace(
        model="gemini-2.5-flash",
        steps=1,
        tool_calls=[ToolCallRecord(step=1, name="submit_evaluation")],
    )
    bad_checks = {c.name: c.passed for c in grade_case(case, bad_result, bad_trace)}
    assert bad_checks["on_call_flag"] is False
    assert bad_checks["score_band"] is False
    assert bad_checks["gap_pattern_1"] is False
    assert bad_checks["agent_grounding"] is False
    assert bad_checks["read_only_safety"] is True


def test_format_eval_report_renders_table() -> None:
    summary = EvalSummary(
        mode="agent",
        model="gemini-2.5-flash",
        timestamp_utc="2026-12-04T00:00:00Z",
        total_cases=1,
        passed_cases=1,
        pass_rate=1.0,
        on_call_accuracy=1.0,
        score_band_accuracy=1.0,
        avg_duration_ms=2500.0,
        avg_steps=2.0,
        total_prompt_tokens=5000,
        total_output_tokens=400,
        results=[
            CaseEvalResult(
                case_id="oncall_and_low_comp",
                company="Meridian Health Tech",
                title="Senior SRE",
                passed=True,
                score=35,
                tier="skip",
                on_call_flag=True,
                expected_on_call=True,
                min_score=0,
                max_score=54,
                duration_ms=2500.0,
                steps=2,
            )
        ],
    )
    md = format_eval_report(summary)
    assert "Golden Eval Report" in md
    assert "`oncall_and_low_comp`" in md
    assert "100.0%" in md
