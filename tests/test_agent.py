"""Offline unit tests for the Stage 2 Gemini tool-use agent loop."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.genai import types as genai_types

from role_scout.agent import (
    JobEvaluationAgent,
    TraceJsonlWriter,
    build_gemini_tools,
    write_trace_jsonl,
)
from role_scout.models import (
    AgentTrace,
    JobPosting,
    ScoreResult,
    ToolCallRecord,
    TraceExportRecord,
)
from role_scout.tools import ToolContext


@dataclass
class FakeFunctionCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeUsage:
    prompt_token_count: int = 100
    candidates_token_count: int = 40


@dataclass
class FakeCandidate:
    content: Any


@dataclass
class FakeResponse:
    function_calls: list[FakeFunctionCall]
    candidates: list[FakeCandidate]
    usage_metadata: FakeUsage = field(default_factory=FakeUsage)


class FakeModelsAPI:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> FakeResponse:
        self.calls.append({"model": model, "contents_len": len(contents), "config": config})
        if not self._responses:
            raise AssertionError("FakeModelsAPI ran out of scripted responses")
        return self._responses.pop(0)


class FakeGeminiClient:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.models = FakeModelsAPI(responses)


def _make_response(*fn_calls: FakeFunctionCall) -> FakeResponse:
    parts = [genai_types.Part.from_text(text=f"calling {fc.name}") for fc in fn_calls]
    return FakeResponse(
        function_calls=list(fn_calls),
        candidates=[FakeCandidate(content=genai_types.Content(role="model", parts=parts))],
    )


def _sample_job() -> JobPosting:
    return JobPosting(
        ats="greenhouse",
        company="Acme",
        external_id="123",
        title="Senior Cloud Security Architect",
        location="Remote - US",
        url="https://example.com/jobs/123",
        description_text="Remote US. $185k-$215k. Python, PostgreSQL, Kafka. No on-call.",
    )


def _make_ctx(tmp_path: Path, *, allow_writes: bool = False) -> ToolContext:
    profile = tmp_path / "profile.md"
    profile.write_text("# Profile\nTarget: Cloud Security Architect. No on-call.\n", encoding="utf-8")
    resumes_dir = tmp_path / "resumes"
    resumes_dir.mkdir()
    resume = resumes_dir / "Candidate_Resume.md"
    resume.write_text("# Jordan Rivera\nPython & Data Platform\n", encoding="utf-8")
    apps = tmp_path / "APPLICATIONS.md"
    apps.write_text("## Passed On\n| Company | Role | Why |\n|---|---|---|\n| Nimbus | Support | On-call |\n", encoding="utf-8")
    interesting = tmp_path / "Interesting Job Postings"
    interesting.mkdir()
    return ToolContext(
        profile_path=profile,
        resume_path=resume,
        resumes_dir=resumes_dir,
        applications_path=apps,
        interesting_dir=interesting,
        allow_writes=allow_writes,
    )


def test_agent_multi_step_loop_and_trace(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, allow_writes=False)
    fake_client = FakeGeminiClient(
        [
            _make_response(
                FakeFunctionCall("get_candidate_profile", {}),
                FakeFunctionCall("search_application_history", {"stage": "passed_on"}),
            ),
            _make_response(
                FakeFunctionCall(
                    "submit_evaluation",
                    {
                        "score": 88,
                        "tier": "strong",
                        "comp_range": "$185k-$215k",
                        "location_remote": "Remote - US",
                        "on_call_flag": False,
                        "on_call_evidence": "",
                        "fit_summary": "Strong Python backend and data platform alignment with no on-call.",
                        "strengths": ["AWS Organizations & IAM", "Security Specialty cert"],
                        "gaps": ["None major"],
                        "questions_to_ask": ["Team size?"],
                    },
                )
            ),
        ]
    )

    agent = JobEvaluationAgent(ctx, client=fake_client, max_steps=5)
    run = agent.evaluate_with_trace(_sample_job())

    assert run.result.score == 88
    assert run.result.tier == "strong"
    assert run.trace.steps == 2
    assert run.trace.terminated_by == "submit_evaluation"
    assert [tc.name for tc in run.trace.tool_calls] == [
        "get_candidate_profile",
        "search_application_history",
        "submit_evaluation",
    ]
    assert run.trace.prompt_tokens == 200
    assert run.trace.output_tokens == 80


def test_agent_recovers_from_invalid_submit_payload(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    fake_client = FakeGeminiClient(
        [
            _make_response(
                FakeFunctionCall(
                    "submit_evaluation",
                    {
                        "score": 150,  # Invalid: > 100
                        "tier": "strong",
                        "fit_summary": "Too high",
                    },
                )
            ),
            _make_response(
                FakeFunctionCall(
                    "submit_evaluation",
                    {
                        "score": 85,
                        "tier": "strong",
                        "fit_summary": "Corrected valid score.",
                    },
                )
            ),
        ]
    )

    agent = JobEvaluationAgent(ctx, client=fake_client, max_steps=4)
    run = agent.evaluate_with_trace(_sample_job())

    assert run.result.score == 85
    assert run.trace.steps == 2
    assert run.trace.tool_calls[0].ok is False
    assert run.trace.tool_calls[1].ok is True


def test_agent_forces_submit_on_final_step(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    fake_client = FakeGeminiClient(
        [
            _make_response(FakeFunctionCall("get_candidate_profile", {})),
            _make_response(
                FakeFunctionCall(
                    "submit_evaluation",
                    {
                        "score": 72,
                        "tier": "worth_a_look",
                        "fit_summary": "Submitted on final step.",
                    },
                )
            ),
        ]
    )

    agent = JobEvaluationAgent(ctx, client=fake_client, max_steps=2)
    run = agent.evaluate_with_trace(_sample_job())

    assert run.trace.terminated_by == "forced_submit"
    last_cfg = fake_client.models.calls[-1]["config"]
    assert last_cfg.tool_config.function_calling_config.allowed_function_names == ["submit_evaluation"]


def test_write_tool_only_exposed_when_allowed() -> None:
    ro_names = {fd.name for fd in build_gemini_tools(allow_writes=False)[0].function_declarations}
    rw_names = {fd.name for fd in build_gemini_tools(allow_writes=True)[0].function_declarations}
    assert "save_interesting_posting" not in ro_names
    assert "save_interesting_posting" in rw_names


class FakeVOSession:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def thinking(self, summary: str, payload: dict[str, Any] | None = None) -> bool:
        self.events.append(("thinking", summary))
        return True

    def log(
        self,
        summary: str,
        payload: dict[str, Any] | None = None,
        status: str = "working",
    ) -> bool:
        self.events.append(("log", summary))
        return True

    def error(self, message: str, payload: dict[str, Any] | None = None) -> bool:
        self.events.append(("error", message))
        return True

    @contextmanager
    def tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        summary: str | None = None,
    ) -> Iterator[None]:
        self.events.append(("tool_start", tool_name))
        try:
            yield
        finally:
            self.events.append(("tool_end", tool_name))


def test_agent_emits_agent_vo_telemetry_events(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, allow_writes=False)
    fake_client = FakeGeminiClient(
        [
            _make_response(FakeFunctionCall("get_candidate_profile", {})),
            _make_response(
                FakeFunctionCall(
                    "submit_evaluation",
                    {
                        "score": 84,
                        "tier": "strong",
                        "fit_summary": "Good match.",
                    },
                )
            ),
        ]
    )
    vo_session = FakeVOSession()

    agent = JobEvaluationAgent(ctx, client=fake_client, max_steps=4)
    run = agent.evaluate_with_trace(_sample_job(), vo_session=vo_session)

    assert run.result.score == 84
    event_types = [ev[0] for ev in vo_session.events]
    assert event_types == [
        "thinking",
        "tool_start",
        "tool_end",
        "thinking",
        "tool_start",
        "tool_end",
        "log",
    ]
    tool_names = [ev[1] for ev in vo_session.events if ev[0] == "tool_start"]
    assert tool_names == ["get_candidate_profile", "submit_evaluation"]


class ScriptedModelsAPI:
    """Fake Models API supporting mixed exceptions and responses keyed by call order."""

    def __init__(self, outcomes: list[FakeResponse | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> FakeResponse:
        self.calls.append({"model": model, "contents_len": len(contents)})
        if not self._outcomes:
            raise AssertionError("ScriptedModelsAPI ran out of scripted outcomes")
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class ScriptedGeminiClient:
    def __init__(self, outcomes: list[FakeResponse | Exception]) -> None:
        self.models = ScriptedModelsAPI(outcomes)


def _submit_response(score: int = 86) -> FakeResponse:
    return _make_response(
        FakeFunctionCall(
            "submit_evaluation",
            {
                "score": score,
                "tier": "strong",
                "fit_summary": "Solid fit.",
            },
        )
    )


def test_agent_retries_transient_503_and_rpm_429(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    sleeps: list[float] = []
    client = ScriptedGeminiClient(
        [
            RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand."),
            RuntimeError("429 RESOURCE_EXHAUSTED: Requests per minute limit exceeded. Please retry in 12.5s."),
            _submit_response(87),
        ]
    )

    agent = JobEvaluationAgent(
        ctx,
        model="gemini-2.5-flash",
        fallback_models=["gemini-3.5-flash-lite"],
        client=client,
        max_steps=3,
        max_retries_per_step=2,
        sleep_fn=sleeps.append,
    )
    run = agent.evaluate_with_trace(_sample_job())

    assert run.result.score == 87
    assert run.trace.model == "gemini-2.5-flash"
    assert [c["model"] for c in client.models.calls] == [
        "gemini-2.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
    ]
    assert sleeps == [5.0, 13.5]


def test_agent_marks_rpd_and_404_models_exhausted_across_jobs(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    sleeps: list[float] = []
    client = ScriptedGeminiClient(
        [
            # Job 1: primary hits daily quota, fallback 1 hits 404, fallback 2 succeeds
            RuntimeError(
                "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20"
            ),
            RuntimeError("404 NOT_FOUND: model no longer available"),
            _submit_response(82),
            # Job 2: skips both exhausted models and goes straight to gemma-4-31b-it
            _submit_response(79),
        ]
    )

    agent = JobEvaluationAgent(
        ctx,
        model="gemini-2.5-flash",
        fallback_models=["gemini-2.5-flash-lite", "gemma-4-31b-it"],
        client=client,
        max_steps=3,
        max_retries_per_step=2,
        sleep_fn=sleeps.append,
    )
    run1 = agent.evaluate_with_trace(_sample_job())
    run2 = agent.evaluate_with_trace(_sample_job())

    assert run1.trace.model == "gemma-4-31b-it"
    assert run2.trace.model == "gemma-4-31b-it"
    assert [c["model"] for c in client.models.calls] == [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-31b-it",
    ]
    # No retries/sleeps wasted on daily quota or 404 errors
    assert sleeps == []


def test_agent_paces_requests_when_interval_configured(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path)
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        now[0] += sec

    client = FakeGeminiClient(
        [
            _make_response(FakeFunctionCall("get_candidate_profile", {})),
            _submit_response(85),
        ]
    )
    agent = JobEvaluationAgent(
        ctx,
        client=client,
        max_steps=3,
        min_request_interval_sec=6.0,
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )
    run = agent.evaluate_with_trace(_sample_job())

    assert run.result.score == 85
    assert sleeps == [6.0]


def test_llm_config_resolved_fallback_models_deduplicates() -> None:
    from role_scout.models import LLMConfig

    cfg = LLMConfig(
        model="gemini-2.5-flash",
        fallback_model="gemini-3.5-flash-lite",
        fallback_models=["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemma-4-31b-it"],
    )
    assert cfg.resolved_fallback_models() == ["gemini-3.5-flash-lite", "gemma-4-31b-it"]


def _sample_trace_record(company: str = "Acme") -> TraceExportRecord:
    return TraceExportRecord(
        timestamp_utc="2026-12-15T12:00:00+00:00",
        source="inspect",
        mode="agent",
        company=company,
        title="Senior Backend Engineer",
        location="Remote - US",
        url="https://example.com/jobs/1",
        result=ScoreResult(
            score=85,
            tier="strong",
            fit_summary="Strong backend fit.",
        ),
        trace=AgentTrace(
            model="gemini-2.5-flash",
            steps=2,
            tool_calls=[
                ToolCallRecord(step=1, name="get_candidate_profile", args={}, result_preview="...", ok=True),
                ToolCallRecord(step=2, name="submit_evaluation", args={"score": 85, "tier": "strong"}, result_preview="accepted", ok=True),
            ],
            prompt_tokens=150,
            output_tokens=45,
        ),
    )


def test_write_trace_jsonl_creates_dirs_round_trips_and_overwrites_or_appends(tmp_path: Path) -> None:
    out_path = tmp_path / "nested" / "traces" / "run.jsonl"
    rec1 = _sample_trace_record("Acme")
    rec2 = _sample_trace_record("Beta")

    returned = write_trace_jsonl([rec1], out_path)
    assert returned == out_path
    assert out_path.exists()

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    loaded1 = TraceExportRecord.model_validate_json(lines[0])
    assert loaded1 == rec1

    # Default overwrite replaces existing content
    write_trace_jsonl([rec2], out_path)
    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert TraceExportRecord.model_validate_json(lines[0]).company == "Beta"

    # Append mode preserves existing records and adds new ones
    with TraceJsonlWriter(out_path, append=True) as writer:
        writer.write(rec1)

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [TraceExportRecord.model_validate_json(line).company for line in lines] == ["Beta", "Acme"]
