"""Golden eval harness for benchmarking Stage 2 scoring (agent vs. single-shot).

Grades deterministic rubric properties (on-call detection, calibrated score band,
expected gap recall, and agent tool-grounding trajectory) with anti-leakage
filtering so eval scores measure real generalization.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from role_scout.agent import JobEvaluationAgent, TraceJsonlWriter
from role_scout.models import (
    AgentTrace,
    AppConfig,
    JobPosting,
    ScoreResult,
    TraceExportRecord,
)
from role_scout.scorer import create_scorer
from role_scout.telemetry import track_job_agent
from role_scout.tools import ToolContext


class GoldenCase(BaseModel):
    id: str
    company: str
    title: str
    location: str = ""
    url: str = "https://example.com/eval"
    posting_file: str | None = None
    description_text: str = ""
    exclude_companies: list[str] = Field(default_factory=list)
    expected_on_call: bool
    min_score: int = Field(..., ge=0, le=100)
    max_score: int = Field(..., ge=0, le=100)
    expected_gap_patterns: list[str] = Field(default_factory=list)
    notes: str = ""


class CheckResult(BaseModel):
    name: str
    passed: bool
    detail: str


class CaseEvalResult(BaseModel):
    case_id: str
    company: str
    title: str
    passed: bool
    score: int
    tier: str
    on_call_flag: bool
    expected_on_call: bool
    min_score: int
    max_score: int
    duration_ms: float
    steps: int = 1
    tools_called: list[str] = Field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    checks: list[CheckResult] = Field(default_factory=list)
    error: str | None = None


class EvalSummary(BaseModel):
    mode: Literal["agent", "single_shot"]
    model: str
    timestamp_utc: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    on_call_accuracy: float
    score_band_accuracy: float
    avg_duration_ms: float
    avg_steps: float
    total_prompt_tokens: int
    total_output_tokens: int
    results: list[CaseEvalResult] = Field(default_factory=list)


def load_golden_cases(yaml_path: Path) -> list[GoldenCase]:
    """Load golden eval cases from YAML and resolve any relative posting_file paths."""
    yaml_path = yaml_path.resolve()
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    cases: list[GoldenCase] = []
    for item in raw.get("cases", []):
        case = GoldenCase.model_validate(item)
        if case.posting_file and not case.description_text:
            p = Path(case.posting_file)
            resolved = p if p.is_absolute() else (yaml_path.parent / p).resolve()
            if not resolved.exists():
                raise FileNotFoundError(
                    f"Golden case '{case.id}' references missing posting_file: {resolved}"
                )
            case.description_text = resolved.read_text(encoding="utf-8")
            if case.url == "https://example.com/eval":
                case.url = f"file://{resolved}"
        cases.append(case)
    return cases


def grade_case(
    case: GoldenCase,
    result: ScoreResult,
    trace: AgentTrace | None = None,
) -> list[CheckResult]:
    """Run deterministic rubric checks against a single ScoreResult (+ optional AgentTrace)."""
    checks: list[CheckResult] = []

    # 1. Hard deal-breaker: on-call detection
    on_call_ok = result.on_call_flag == case.expected_on_call
    checks.append(
        CheckResult(
            name="on_call_flag",
            passed=on_call_ok,
            detail=f"got={result.on_call_flag}, expected={case.expected_on_call}",
        )
    )

    # 2. Score calibration band
    score_ok = case.min_score <= result.score <= case.max_score
    checks.append(
        CheckResult(
            name="score_band",
            passed=score_ok,
            detail=f"got={result.score}, expected=[{case.min_score}, {case.max_score}]",
        )
    )

    # 3. Expected gap / red-flag keyword recall
    combined_text = "\n".join(
        [result.fit_summary, result.on_call_evidence, result.comp_range, *result.gaps]
    )
    for idx, pattern in enumerate(case.expected_gap_patterns, start=1):
        matched = bool(re.search(pattern, combined_text, re.IGNORECASE))
        checks.append(
            CheckResult(
                name=f"gap_pattern_{idx}",
                passed=matched,
                detail=f"pattern=/{pattern}/ -> {'matched' if matched else 'MISSING'}",
            )
        )

    # 4. Agent-mode trajectory checks (grounding + read-only safety)
    if trace is not None:
        called_names = [tc.name for tc in trace.tool_calls]
        grounded = (
            ("get_candidate_profile" in called_names or "get_resume" in called_names)
            and "search_application_history" in called_names
        )
        checks.append(
            CheckResult(
                name="agent_grounding",
                passed=grounded,
                detail=f"tools={called_names}",
            )
        )
        no_writes = "save_interesting_posting" not in called_names and trace.saved_posting_path is None
        checks.append(
            CheckResult(
                name="read_only_safety",
                passed=no_writes,
                detail="no write tools invoked" if no_writes else "UNEXPECTED WRITE",
            )
        )

    return checks


def run_eval_suite(
    cfg: AppConfig,
    cases: list[GoldenCase],
    *,
    mode: Literal["agent", "single_shot"] = "agent",
    model_override: str | None = None,
    trace_out: Path | None = None,
) -> EvalSummary:
    """Execute all golden cases in read-only mode and compute aggregate eval metrics."""
    model_name = model_override or cfg.llm.model
    resume_text = cfg.paths.resume.read_text(encoding="utf-8")
    profile_text = cfg.paths.profile.read_text(encoding="utf-8")

    single_scorer = (
        create_scorer(
            cfg.llm,
            resume_text=resume_text,
            profile_text=profile_text,
            provider_override="gemini",
            model_override=model_name,
        )
        if mode == "single_shot"
        else None
    )

    results: list[CaseEvalResult] = []
    with ExitStack() as stack:
        vo_session = stack.enter_context(
            track_job_agent(
                f"Role Scout Eval ({mode})",
                model=model_name,
                metadata={"command": "eval", "mode": mode, "total_cases": len(cases)},
            )
        )
        trace_writer = (
            stack.enter_context(TraceJsonlWriter(trace_out))
            if trace_out is not None
            else None
        )
        for idx, case in enumerate(cases, start=1):
            print(f"[eval:{mode}] ({idx}/{len(cases)}) {case.id} — {case.company}: {case.title}")
            job = JobPosting(
                ats="greenhouse",
                company=case.company,
                external_id=f"eval:{case.id}",
                title=case.title,
                location=case.location,
                url=case.url,
                description_text=case.description_text,
            )

            t0 = time.perf_counter()
            try:
                if mode == "agent":
                    tool_ctx = ToolContext.from_config(
                        cfg,
                        allow_writes=False,
                        exclude_companies=set(case.exclude_companies),
                    )
                    agent = JobEvaluationAgent(
                        tool_ctx=tool_ctx,
                        model=model_name,
                        fallback_models=cfg.llm.resolved_fallback_models(),
                        max_steps=cfg.llm.agent_max_steps,
                        min_request_interval_sec=cfg.llm.min_request_interval_sec,
                        max_retries_per_step=cfg.llm.max_retries_per_step,
                    )
                    run = agent.evaluate_with_trace(job, vo_session=vo_session)
                    score_res = run.result
                    trace = run.trace
                    duration_ms = trace.total_duration_ms
                    steps = trace.steps
                    tools_called = [tc.name for tc in trace.tool_calls]
                    p_tok = trace.prompt_tokens
                    o_tok = trace.output_tokens
                else:
                    assert single_scorer is not None
                    vo_session.thinking(
                        f"Eval ({idx}/{len(cases)}): {case.company} — {case.title}",
                        payload={"case_id": case.id},
                    )
                    score_res = single_scorer.score(job)
                    trace = None
                    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    steps = 1
                    tools_called = []
                    p_tok = 0
                    o_tok = 0

                checks = grade_case(case, score_res, trace)
                all_passed = all(c.passed for c in checks)
                results.append(
                    CaseEvalResult(
                        case_id=case.id,
                        company=case.company,
                        title=case.title,
                        passed=all_passed,
                        score=score_res.score,
                        tier=score_res.tier,
                        on_call_flag=score_res.on_call_flag,
                        expected_on_call=case.expected_on_call,
                        min_score=case.min_score,
                        max_score=case.max_score,
                        duration_ms=duration_ms,
                        steps=steps,
                        tools_called=tools_called,
                        prompt_tokens=p_tok,
                        output_tokens=o_tok,
                        checks=checks,
                    )
                )
                if trace_writer is not None:
                    trace_writer.write(
                        TraceExportRecord(
                            timestamp_utc=datetime.now(timezone.utc).isoformat(),
                            source="eval",
                            mode=mode,
                            case_id=case.id,
                            company=case.company,
                            title=case.title,
                            location=case.location,
                            url=case.url,
                            result=score_res,
                            trace=trace,
                            passed=all_passed,
                            error=None,
                        )
                    )
                status = "PASS" if all_passed else "FAIL"
                vo_session.log(
                    f"[{status}] {case.id}: score={score_res.score} (band {case.min_score}-{case.max_score})",
                    payload={"case_id": case.id, "passed": all_passed, "score": score_res.score},
                )
                print(
                    f"           -> {status} | score={score_res.score} "
                    f"(band {case.min_score}-{case.max_score}) | on_call={score_res.on_call_flag} "
                    f"| {duration_ms:.0f} ms"
                )
            except Exception as exc:  # noqa: BLE001
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                vo_session.error(f"Eval case {case.id} failed: {exc}")
                results.append(
                    CaseEvalResult(
                        case_id=case.id,
                        company=case.company,
                        title=case.title,
                        passed=False,
                        score=0,
                        tier="skip",
                        on_call_flag=False,
                        expected_on_call=case.expected_on_call,
                        min_score=case.min_score,
                        max_score=case.max_score,
                        duration_ms=duration_ms,
                        error=str(exc),
                    )
                )
                if trace_writer is not None:
                    trace_writer.write(
                        TraceExportRecord(
                            timestamp_utc=datetime.now(timezone.utc).isoformat(),
                            source="eval",
                            mode=mode,
                            case_id=case.id,
                            company=case.company,
                            title=case.title,
                            location=case.location,
                            url=case.url,
                            result=None,
                            trace=None,
                            passed=False,
                            error=str(exc),
                        )
                    )
                print(f"           -> ERROR: {exc}")

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    on_call_ok = sum(1 for r in results if r.error is None and r.on_call_flag == r.expected_on_call)
    band_ok = sum(
        1 for r in results if r.error is None and r.min_score <= r.score <= r.max_score
    )

    return EvalSummary(
        mode=mode,
        model=model_name,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        total_cases=total,
        passed_cases=passed_count,
        pass_rate=round(passed_count / total, 3) if total else 0.0,
        on_call_accuracy=round(on_call_ok / total, 3) if total else 0.0,
        score_band_accuracy=round(band_ok / total, 3) if total else 0.0,
        avg_duration_ms=round(sum(r.duration_ms for r in results) / total, 1) if total else 0.0,
        avg_steps=round(sum(r.steps for r in results) / total, 2) if total else 0.0,
        total_prompt_tokens=sum(r.prompt_tokens for r in results),
        total_output_tokens=sum(r.output_tokens for r in results),
        results=results,
    )


def format_eval_report(summary: EvalSummary) -> str:
    """Format an EvalSummary as a readable Markdown scorecard."""
    lines = [
        f"## Golden Eval Report — `{summary.mode}` (`{summary.model}`)",
        "",
        f"- **Overall Pass Rate:** {summary.passed_cases}/{summary.total_cases} ({summary.pass_rate * 100:.1f}%)",
        f"- **On-Call Accuracy:** {summary.on_call_accuracy * 100:.1f}%",
        f"- **Score Band Accuracy:** {summary.score_band_accuracy * 100:.1f}%",
        f"- **Avg Latency:** {summary.avg_duration_ms:.0f} ms | **Avg Steps:** {summary.avg_steps:.2f}",
    ]
    if summary.total_prompt_tokens:
        lines.append(
            f"- **Total Tokens:** {summary.total_prompt_tokens} in / {summary.total_output_tokens} out"
        )
    lines.extend(
        [
            "",
            "| Case | Result | Score (Target) | On-Call | Steps | Latency | Notes / Failed Checks |",
            "|---|---|---|---|---:|---:|---|",
        ]
    )
    for r in summary.results:
        badge = "PASS" if r.passed else "FAIL"
        on_call_str = f"{r.on_call_flag} (exp {r.expected_on_call})"
        if r.error:
            detail = f"ERROR: {r.error}"
        else:
            failed = [f"{c.name}: {c.detail}" for c in r.checks if not c.passed]
            detail = "; ".join(failed) if failed else "All checks passed"
        lines.append(
            f"| `{r.case_id}` | {badge} | {r.score} ({r.min_score}-{r.max_score}) | "
            f"{on_call_str} | {r.steps} | {r.duration_ms:.0f} ms | {detail} |"
        )
    return "\n".join(lines)


def save_eval_report(summary: EvalSummary, out_dir: Path) -> Path:
    """Persist an EvalSummary as JSON for cross-run comparison."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"{stamp}_{summary.mode}.json"
    out_path.write_text(json.dumps(summary.model_dump(), indent=2), encoding="utf-8")
    return out_path
