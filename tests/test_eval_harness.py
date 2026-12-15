"""Offline unit tests for the Phase 2 golden eval harness and anti-leakage filter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from role_scout.agent import AgentRunResult
from role_scout.cli import main as cli_main
from role_scout.eval_harness import (
    CaseEvalResult,
    EvalSummary,
    GoldenCase,
    format_eval_report,
    grade_case,
    load_golden_cases,
    run_eval_suite,
)
from role_scout.models import (
    AgentTrace,
    AppConfig,
    PathsConfig,
    ScoreResult,
    ToolCallRecord,
    TraceExportRecord,
)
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


def _make_test_config(tmp_path: Path) -> tuple[AppConfig, Path]:
    resume = tmp_path / "resume.md"
    resume.write_text("# Candidate Resume\nPython backend", encoding="utf-8")
    profile = tmp_path / "profile.md"
    profile.write_text("# Profile\nRemote US, no on-call.", encoding="utf-8")
    apps = tmp_path / "APPLICATIONS.md"
    apps.write_text("## Passed On\n", encoding="utf-8")
    interesting = tmp_path / "interesting"
    interesting.mkdir()
    digest_dir = tmp_path / "digests"
    digest_dir.mkdir()
    db_path = tmp_path / "jobs.db"

    cfg_path = tmp_path / "config.yaml"
    cfg_data = {
        "paths": {
            "resume": str(resume),
            "resumes_dir": str(tmp_path),
            "applications": str(apps),
            "profile": str(profile),
            "digest_dir": str(digest_dir),
            "interesting_dir": str(interesting),
            "db": str(db_path),
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    cfg = AppConfig(
        paths=PathsConfig(
            resume=resume,
            resumes_dir=tmp_path,
            applications=apps,
            profile=profile,
            digest_dir=digest_dir,
            interesting_dir=interesting,
            db=db_path,
        )
    )
    return cfg, cfg_path


def test_run_eval_suite_exports_agent_traces_to_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, _ = _make_test_config(tmp_path)
    cases = [
        GoldenCase(
            id="case_pass",
            company="Acme",
            title="Senior Backend Engineer",
            location="Remote - US",
            expected_on_call=False,
            min_score=80,
            max_score=95,
        ),
        GoldenCase(
            id="case_error",
            company="Broken Corp",
            title="Staff Engineer",
            expected_on_call=False,
            min_score=50,
            max_score=80,
        ),
    ]

    class FakeAgent:
        def __init__(self, tool_ctx: Any, **kwargs: Any) -> None:
            self.tool_ctx = tool_ctx

        def evaluate_with_trace(self, job: Any, vo_session: Any = None) -> AgentRunResult:
            if job.company == "Broken Corp":
                raise RuntimeError("simulated API error")
            return AgentRunResult(
                result=ScoreResult(
                    score=88,
                    tier="strong",
                    on_call_flag=False,
                    fit_summary="Strong backend fit.",
                ),
                trace=AgentTrace(
                    model="gemini-2.5-flash",
                    steps=2,
                    tool_calls=[
                        ToolCallRecord(step=1, name="get_candidate_profile"),
                        ToolCallRecord(step=1, name="search_application_history"),
                        ToolCallRecord(step=2, name="submit_evaluation"),
                    ],
                    total_duration_ms=123.4,
                    prompt_tokens=200,
                    output_tokens=50,
                ),
            )

    monkeypatch.setattr("role_scout.eval_harness.JobEvaluationAgent", FakeAgent)

    trace_out = tmp_path / "out" / "eval_traces.jsonl"
    summary = run_eval_suite(cfg, cases, mode="agent", trace_out=trace_out)

    assert summary.total_cases == 2
    assert summary.passed_cases == 1
    assert trace_out.exists()

    records = [
        TraceExportRecord.model_validate_json(line)
        for line in trace_out.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2

    rec_ok, rec_err = records
    assert rec_ok.source == "eval"
    assert rec_ok.mode == "agent"
    assert rec_ok.case_id == "case_pass"
    assert rec_ok.passed is True
    assert rec_ok.error is None
    assert rec_ok.result is not None and rec_ok.result.score == 88
    assert rec_ok.trace is not None
    assert [tc.name for tc in rec_ok.trace.tool_calls] == [
        "get_candidate_profile",
        "search_application_history",
        "submit_evaluation",
    ]

    assert rec_err.source == "eval"
    assert rec_err.case_id == "case_error"
    assert rec_err.passed is False
    assert rec_err.error == "simulated API error"
    assert rec_err.result is None
    assert rec_err.trace is None


def test_run_eval_suite_exports_single_shot_records_to_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, _ = _make_test_config(tmp_path)
    cases = [
        GoldenCase(
            id="case_single",
            company="Acme",
            title="Backend Engineer",
            expected_on_call=False,
            min_score=70,
            max_score=90,
        )
    ]

    class FakeScorer:
        def score(self, job: Any) -> ScoreResult:
            return ScoreResult(
                score=78,
                tier="worth_a_look",
                on_call_flag=False,
                fit_summary="Good match.",
            )

    monkeypatch.setattr("role_scout.eval_harness.create_scorer", lambda *a, **kw: FakeScorer())

    trace_out = tmp_path / "single_shot.jsonl"
    summary = run_eval_suite(cfg, cases, mode="single_shot", trace_out=trace_out)

    assert summary.passed_cases == 1
    lines = trace_out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = TraceExportRecord.model_validate_json(lines[0])
    assert rec.source == "eval"
    assert rec.mode == "single_shot"
    assert rec.case_id == "case_single"
    assert rec.passed is True
    assert rec.result is not None and rec.result.score == 78
    assert rec.trace is None


def test_cli_inspect_and_eval_trace_out_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, cfg_path = _make_test_config(tmp_path)
    posting = tmp_path / "Acme-Senior-Backend.txt"
    posting.write_text("Remote US backend role.", encoding="utf-8")

    class FakeInspectAgent:
        def __init__(self, tool_ctx: Any, **kwargs: Any) -> None:
            self.tool_ctx = tool_ctx

        def evaluate_with_trace(self, job: Any, vo_session: Any = None) -> AgentRunResult:
            return AgentRunResult(
                result=ScoreResult(
                    score=90,
                    tier="strong",
                    fit_summary="Great fit.",
                ),
                trace=AgentTrace(
                    model="gemini-2.5-flash",
                    steps=1,
                    tool_calls=[ToolCallRecord(step=1, name="submit_evaluation")],
                ),
            )

    monkeypatch.setattr("role_scout.cli.JobEvaluationAgent", FakeInspectAgent)

    inspect_trace = tmp_path / "inspect.jsonl"
    rc = cli_main(
        [
            "--config",
            str(cfg_path),
            "inspect",
            str(posting),
            "--trace-out",
            str(inspect_trace),
        ]
    )
    assert rc == 0
    inspect_lines = inspect_trace.read_text(encoding="utf-8").splitlines()
    assert len(inspect_lines) == 1
    insp_rec = TraceExportRecord.model_validate_json(inspect_lines[0])
    assert insp_rec.source == "inspect"
    assert insp_rec.mode == "agent"
    assert insp_rec.company == "Acme"
    assert insp_rec.result is not None and insp_rec.result.score == 90
    assert insp_rec.trace is not None and insp_rec.trace.steps == 1

    cases_yaml = tmp_path / "cases.yaml"
    cases_yaml.write_text(
        yaml.safe_dump(
            {
                "cases": [
                    {
                        "id": "cli_case",
                        "company": "Acme",
                        "title": "Senior Backend Engineer",
                        "description_text": "Remote US.",
                        "expected_on_call": False,
                        "min_score": 80,
                        "max_score": 95,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("role_scout.eval_harness.JobEvaluationAgent", FakeInspectAgent)
    eval_trace = tmp_path / "eval_cli.jsonl"
    rc_eval = cli_main(
        [
            "--config",
            str(cfg_path),
            "eval",
            "--mode",
            "agent",
            "--cases-file",
            str(cases_yaml),
            "--trace-out",
            str(eval_trace),
        ]
    )
    assert rc_eval == 1  # agent_grounding check fails (only submit_evaluation called)
    eval_lines = eval_trace.read_text(encoding="utf-8").splitlines()
    assert len(eval_lines) == 1
    eval_rec = TraceExportRecord.model_validate_json(eval_lines[0])
    assert eval_rec.source == "eval"
    assert eval_rec.case_id == "cli_case"
    assert eval_rec.passed is False
