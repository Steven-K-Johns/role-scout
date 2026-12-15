"""Stage 2 tool-using AI agent built directly on google-genai function calling.

No agent frameworks: this module implements the core ReAct loop explicitly so
every turn, tool call, safety gate, token count, and termination condition is
transparent and testable.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, TextIO

from google import genai
from google.genai import types as genai_types
from pydantic import ValidationError

from role_scout.models import (
    AgentTrace,
    JobPosting,
    ScoreResult,
    ToolCallRecord,
    TraceExportRecord,
)
from role_scout.scorer import MAX_JD_CHARS, format_openings_context
from role_scout.telemetry import NoOpAgentSession, track_job_agent
from role_scout.tools import ToolContext, execute_tool


@dataclass
class AgentRunResult:
    """Combined structured score + execution trace from one agent run."""

    result: ScoreResult
    trace: AgentTrace


def _build_system_instruction(strong_threshold: int, allow_writes: bool) -> str:
    save_rule = (
        f"4. If the role is a genuine Strong Match (score >= {strong_threshold}, no on-call deal-breaker, "
        "remote US), call `list_saved_postings` first to check for duplicates, and if not already saved, "
        "call `save_interesting_posting` with a clean filename like `Company-Role-Title`.\n"
        if allow_writes
        else "4. Saving postings is disabled in this run (read-only mode).\n"
    )
    return (
        "You are a candid, calibrated technical career advisor and job-evaluation agent.\n"
        "You have tools to inspect the candidate's rubric, resume(s), and past application decisions.\n\n"
        "Follow this workflow for every job posting:\n"
        "1. Call `get_candidate_profile` and `get_resume` to ground your evaluation in the candidate's "
        "actual rubric, hard deal-breakers, strengths, and known gaps.\n"
        "2. Call `search_application_history` (for example with stage='passed_on' and/or keywords matching "
        "the company, role type, or recurring constraints like 'on-call' or 'hybrid') so your score reflects the "
        "candidate's real-world decisions and preferences.\n"
        "3. Evaluate the posting honestly. Never inflate scores to be polite. Enforce hard deal-breakers "
        "strictly: explicit on-call / pager rotations, non-remote attendance outside the candidate's target "
        "region, listed compensation below the candidate's floor in profile.md, or pure queue-driven support "
        "must set the relevant flags/gaps and push the score below 50.\n"
        f"{save_rule}"
        "5. Finish by calling `submit_evaluation` with your complete structured assessment. "
        "You may batch independent read tool calls in the same turn to save steps.\n"
    )


def build_agent_job_prompt(
    job: JobPosting,
    *,
    openings: list[JobPosting] | None = None,
    display_title: str | None = None,
) -> str:
    jd = job.description_text.strip()
    if len(jd) > MAX_JD_CHARS:
        jd = jd[:MAX_JD_CHARS] + "\n...[truncated]"
    cluster_block = format_openings_context(openings, display_title, is_agent=True)
    return (
        "Investigate and evaluate the following job posting using your tools, then call "
        "`submit_evaluation` with your calibrated assessment.\n\n"
        f"Company: {job.company}\n"
        f"Title: {job.title}\n"
        f"Location: {job.location or 'Not specified'}\n"
        f"Department: {job.department or 'Not specified'}\n"
        f"URL: {job.url}\n"
        f"{cluster_block}\n"
        "=== JOB DESCRIPTION ===\n"
        f"{jd}\n"
    )


def build_gemini_tools(*, allow_writes: bool) -> list[genai_types.Tool]:
    """Build Gemini FunctionDeclarations from our shared tool definitions."""
    declarations: list[genai_types.FunctionDeclaration] = [
        genai_types.FunctionDeclaration(
            name="get_candidate_profile",
            description=(
                "Read the candidate's profile.md containing target roles, hard deal-breakers, "
                "core strengths, known gaps, and scoring calibration bands."
            ),
            parameters_json_schema={"type": "object", "properties": {}},
        ),
        genai_types.FunctionDeclaration(
            name="get_resume",
            description=(
                "Read the candidate's resume in Markdown. Pass variant='default' for the main resume "
                "or a keyword like 'Backend' or 'DataPlatform' for a tailored variant."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "variant": {
                        "type": "string",
                        "description": "Resume variant name or 'default'.",
                    }
                },
            },
        ),
        genai_types.FunctionDeclaration(
            name="search_application_history",
            description=(
                "Search APPLICATIONS.md for past Interested, Applied, Passed On, or Rejected roles "
                "and the candidate's notes/reasons. Useful for calibrating against past decisions."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional keywords to match across company, role, and notes.",
                    },
                    "stage": {
                        "type": "string",
                        "enum": ["all", "interested", "applied", "passed_on", "rejected"],
                        "description": "Filter by application stage (default: 'all').",
                    },
                },
            },
        ),
        genai_types.FunctionDeclaration(
            name="list_saved_postings",
            description="List filenames already saved in Interesting Job Postings/ to avoid duplicates.",
            parameters_json_schema={"type": "object", "properties": {}},
        ),
    ]

    if allow_writes:
        declarations.append(
            genai_types.FunctionDeclaration(
                name="save_interesting_posting",
                description=(
                    "Save a Strong Match job posting to Interesting Job Postings/. "
                    "Only call this for genuine strong matches after checking list_saved_postings."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "filename": {
                            "type": "string",
                            "description": "Short filename without path, e.g. 'Company-Role-Title'.",
                        },
                        "company": {"type": "string"},
                        "title": {"type": "string"},
                        "url": {"type": "string"},
                        "summary_header": {
                            "type": "string",
                            "description": "2-3 line summary of comp, remote status, and why it's strong.",
                        },
                        "job_description": {
                            "type": "string",
                            "description": "Full text of the job posting.",
                        },
                    },
                    "required": [
                        "filename",
                        "company",
                        "title",
                        "url",
                        "summary_header",
                        "job_description",
                    ],
                },
            )
        )

    declarations.append(
        genai_types.FunctionDeclaration(
            name="submit_evaluation",
            description=(
                "Terminal tool: submit the final structured job evaluation and end the agent loop."
            ),
            parameters_json_schema=ScoreResult.model_json_schema(),
        )
    )

    return [genai_types.Tool(function_declarations=declarations)]


def _preview_json(data: Any, limit: int = 240) -> str:
    try:
        text = json.dumps(data, ensure_ascii=False)
    except TypeError:
        text = str(data)
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True if the error indicates a per-day quota or zero free-tier cap."""
    msg = str(exc).lower()
    if "429" not in msg and "resource_exhausted" not in msg and "quota" not in msg:
        return False
    return any(
        marker in msg
        for marker in (
            "perday",
            "per day",
            "requests per day",
            "limit: 0",
            "'quotavalue': '0'",
            '"quotavalue": "0"',
        )
    )


def _is_model_unavailable_error(exc: Exception) -> bool:
    """Return True if the model is deprecated, missing, or 404 NOT_FOUND."""
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg or "no longer available" in msg


def _is_transient_retryable_error(exc: Exception) -> bool:
    """Return True for transient 503/5xx or per-minute 429 rate-limit errors."""
    if _is_daily_quota_error(exc) or _is_model_unavailable_error(exc):
        return False
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "503",
            "unavailable",
            "429",
            "resource_exhausted",
            "rate limit",
            "500",
            "502",
            "504",
        )
    )


def _extract_retry_delay_sec(
    exc: Exception,
    default_sec: float,
    max_sec: float = 65.0,
) -> float:
    """Extract a bounded retry delay in seconds from a Gemini API error message."""
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s\b", msg, flags=re.IGNORECASE)
    if not m:
        m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
    if m:
        parsed = float(m.group(1))
        return max(1.0, min(parsed + 1.0, max_sec))
    return max(1.0, min(default_sec, max_sec))


class JobEvaluationAgent:
    """Explicit multi-turn Gemini function-calling agent implementing JobScorer."""

    provider_name = "gemini-agent"

    def __init__(
        self,
        tool_ctx: ToolContext,
        *,
        model: str = "gemini-2.5-flash",
        fallback_model: str | None = None,
        fallback_models: list[str] | None = None,
        max_steps: int = 8,
        min_request_interval_sec: float = 0.0,
        max_retries_per_step: int = 2,
        api_key: str | None = None,
        client: Any | None = None,
        vo_client: Any | None = None,
        vo_enabled: bool = True,
        agent_name: str = "Job Evaluation Agent",
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tool_ctx = tool_ctx
        self.model_name = model

        # Build ordered, deduplicated fallback list supporting both legacy fallback_model and fallback_models.
        raw_fallbacks: list[str] = []
        if fallback_model:
            raw_fallbacks.append(fallback_model)
        if fallback_models:
            raw_fallbacks.extend(fallback_models)
        seen: set[str] = {model}
        self.fallback_models: list[str] = []
        for fb in raw_fallbacks:
            if fb and fb not in seen:
                seen.add(fb)
                self.fallback_models.append(fb)
        self.fallback_model = self.fallback_models[0] if self.fallback_models else None

        self.max_steps = max(2, max_steps)
        self.min_request_interval_sec = max(0.0, min_request_interval_sec)
        self.max_retries_per_step = max(0, max_retries_per_step)
        self.vo_client = vo_client
        self.vo_enabled = vo_enabled
        self.agent_name = agent_name
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_at: float | None = None
        self._exhausted_models: set[str] = set()

        if client is not None:
            self.client = client
        else:
            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to .env."
                )
            self.client = genai.Client(
                api_key=key,
                http_options=genai_types.HttpOptions(api_version="v1beta"),
            )

        self.system_instruction = _build_system_instruction(
            strong_threshold=tool_ctx.strong_threshold,
            allow_writes=tool_ctx.allow_writes,
        )
        self.tools = build_gemini_tools(allow_writes=tool_ctx.allow_writes)

    def _run_loop(
        self,
        model: str,
        job: JobPosting,
        vo_session: Any | None = None,
        *,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> AgentRunResult:
        session = vo_session if vo_session is not None else NoOpAgentSession()
        started = time.perf_counter()
        contents: list[Any] = [
            genai_types.Content(
                role="user",
                parts=[
                    genai_types.Part.from_text(
                        text=build_agent_job_prompt(
                            job, openings=openings, display_title=display_title
                        )
                    )
                ],
            )
        ]

        tool_calls: list[ToolCallRecord] = []
        saved_posting_path: str | None = None
        prompt_tokens = 0
        output_tokens = 0

        for step in range(1, self.max_steps + 1):
            is_last_step = step == self.max_steps
            fc_config = (
                genai_types.FunctionCallingConfig(
                    mode=genai_types.FunctionCallingConfigMode.ANY,
                    allowed_function_names=["submit_evaluation"],
                )
                if is_last_step
                else genai_types.FunctionCallingConfig(
                    mode=genai_types.FunctionCallingConfigMode.ANY,
                )
            )

            session.thinking(
                f"Step {step}/{self.max_steps}: evaluating {job.company} — {job.title}",
                payload={
                    "company": job.company,
                    "title": job.title,
                    "step": step,
                    "max_steps": self.max_steps,
                    "model": model,
                },
            )

            response = self._call_generate_content(
                model=model,
                contents=contents,
                config=genai_types.GenerateContentConfig(
                    system_instruction=self.system_instruction,
                    temperature=0.1,
                    tools=self.tools,
                    tool_config=genai_types.ToolConfig(function_calling_config=fc_config),
                ),
                vo_session=session,
            )

            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                prompt_tokens += getattr(usage, "prompt_token_count", 0) or 0
                output_tokens += getattr(usage, "candidates_token_count", 0) or 0

            # Append model turn (preserves function calls and any thought signatures).
            candidates = getattr(response, "candidates", None) or []
            if candidates and getattr(candidates[0], "content", None) is not None:
                contents.append(candidates[0].content)

            fn_calls = getattr(response, "function_calls", None) or []
            if not fn_calls:
                contents.append(
                    genai_types.Content(
                        role="user",
                        parts=[
                            genai_types.Part.from_text(
                                text="Please call a tool or call `submit_evaluation` to finish."
                            )
                        ],
                    )
                )
                continue

            response_parts: list[genai_types.Part] = []

            for fc in fn_calls:
                name = fc.name
                args = dict(fc.args or {})
                t0 = time.perf_counter()

                if name == "submit_evaluation":
                    try:
                        with session.tool(
                            name,
                            args={"score": args.get("score"), "tier": args.get("tier")},
                            summary=f"Submitting evaluation for {job.company}",
                        ):
                            score_result = ScoreResult.model_validate(args)
                    except ValidationError as exc:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        err_payload = {"error": f"Validation error: {exc}"}
                        tool_calls.append(
                            ToolCallRecord(
                                step=step,
                                name=name,
                                args=args,
                                result_preview=_preview_json(err_payload),
                                ok=False,
                                duration_ms=round(elapsed_ms, 2),
                            )
                        )
                        response_parts.append(
                            genai_types.Part.from_function_response(
                                name=name,
                                response=err_payload,
                            )
                        )
                        continue

                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    tool_calls.append(
                        ToolCallRecord(
                            step=step,
                            name=name,
                            args={"score": score_result.score, "tier": score_result.tier},
                            result_preview="accepted",
                            ok=True,
                            duration_ms=round(elapsed_ms, 2),
                        )
                    )
                    trace = AgentTrace(
                        model=model,
                        steps=step,
                        tool_calls=tool_calls,
                        saved_posting_path=saved_posting_path,
                        total_duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        prompt_tokens=prompt_tokens,
                        output_tokens=output_tokens,
                        terminated_by="forced_submit" if is_last_step else "submit_evaluation",
                    )
                    session.log(
                        f"Scored {job.company} — {job.title}: {score_result.score} ({score_result.tier})",
                        payload={
                            "company": job.company,
                            "title": job.title,
                            "score": score_result.score,
                            "tier": score_result.tier,
                            "steps": step,
                            "saved_posting_path": saved_posting_path,
                        },
                    )
                    return AgentRunResult(result=score_result, trace=trace)

                # Non-terminal domain tool execution.
                with session.tool(name, args=args, summary=f"Running {name}"):
                    tool_result = execute_tool(self.tool_ctx, name, args)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ok = "error" not in tool_result
                if name == "save_interesting_posting" and tool_result.get("saved"):
                    saved_posting_path = str(tool_result.get("path"))

                tool_calls.append(
                    ToolCallRecord(
                        step=step,
                        name=name,
                        args=args,
                        result_preview=_preview_json(tool_result),
                        ok=ok,
                        duration_ms=round(elapsed_ms, 2),
                    )
                )
                response_parts.append(
                    genai_types.Part.from_function_response(
                        name=name,
                        response=tool_result,
                    )
                )

            if response_parts:
                contents.append(genai_types.Content(role="user", parts=response_parts))

        raise RuntimeError(
            f"Agent exceeded max_steps ({self.max_steps}) without a valid submit_evaluation call."
        )

    def _pace_request(self) -> None:
        if self.min_request_interval_sec > 0 and self._last_request_at is not None:
            elapsed = self._clock() - self._last_request_at
            remaining = self.min_request_interval_sec - elapsed
            if remaining > 0:
                self._sleep(remaining)
        self._last_request_at = self._clock()

    def _call_generate_content(
        self,
        *,
        model: str,
        contents: list[Any],
        config: genai_types.GenerateContentConfig,
        vo_session: Any,
    ) -> Any:
        for attempt in range(self.max_retries_per_step + 1):
            self._pace_request()
            try:
                return self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                if _is_daily_quota_error(exc) or _is_model_unavailable_error(exc):
                    self._exhausted_models.add(model)
                    vo_session.log(
                        f"Marking model {model} unavailable for remainder of run",
                        payload={"model": model, "error": str(exc)[:300]},
                    )
                    raise
                if _is_transient_retryable_error(exc) and attempt < self.max_retries_per_step:
                    delay = _extract_retry_delay_sec(exc, default_sec=5.0 * (2**attempt))
                    vo_session.log(
                        f"Transient error on {model}; retrying in {delay:.1f}s (attempt {attempt + 1}/{self.max_retries_per_step})",
                        payload={"model": model, "delay_sec": delay, "error": str(exc)[:200]},
                    )
                    self._sleep(delay)
                    continue
                raise

    def _run_with_fallback(
        self,
        job: JobPosting,
        vo_session: Any,
        *,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> AgentRunResult:
        chain = [self.model_name, *self.fallback_models]
        candidates = [m for m in chain if m not in self._exhausted_models]
        if not candidates:
            raise RuntimeError(
                f"All configured models exhausted or unavailable for this run: {', '.join(chain)}"
            )

        last_exc: Exception | None = None
        for idx, candidate in enumerate(candidates):
            try:
                return self._run_loop(
                    candidate,
                    job,
                    vo_session=vo_session,
                    openings=openings,
                    display_title=display_title,
                )
            except Exception as exc:
                last_exc = exc
                remaining = [m for m in candidates[idx + 1 :] if m not in self._exhausted_models]
                if remaining:
                    vo_session.log(
                        f"Model {candidate} failed; falling back to {remaining[0]}",
                        payload={"error": str(exc)[:300], "fallback_model": remaining[0]},
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def evaluate_with_trace(
        self,
        job: JobPosting,
        *,
        vo_session: Any | None = None,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> AgentRunResult:
        """Run the agent loop and return both the ScoreResult and full AgentTrace."""
        if vo_session is not None:
            return self._run_with_fallback(
                job, vo_session, openings=openings, display_title=display_title
            )

        with track_job_agent(
            self.agent_name,
            model=self.model_name,
            client=self.vo_client,
            metadata={"company": job.company, "title": job.title},
            enabled=self.vo_enabled,
        ) as session:
            return self._run_with_fallback(
                job, session, openings=openings, display_title=display_title
            )

    def score(
        self,
        job: JobPosting,
        *,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> ScoreResult:
        """JobScorer protocol method: returns only the structured ScoreResult."""
        return self.evaluate_with_trace(
            job, openings=openings, display_title=display_title
        ).result


def format_trace(run: AgentRunResult) -> str:
    """Render a human-readable summary of an agent run and its tool-call trace."""
    t = run.trace
    r = run.result
    lines = [
        f"=== Agent Trace ({t.model}) ===",
        (
            f"Steps: {t.steps} | Duration: {t.total_duration_ms:.0f} ms | "
            f"Tokens: {t.prompt_tokens} in / {t.output_tokens} out | Exit: {t.terminated_by}"
        ),
    ]
    if t.saved_posting_path:
        lines.append(f"Saved posting: {t.saved_posting_path}")
    lines.append("")
    lines.append("Tool calls:")
    for tc in t.tool_calls:
        status = "OK" if tc.ok else "ERR"
        args_str = json.dumps(tc.args, ensure_ascii=False)
        lines.append(f"  [step {tc.step}] {tc.name}({args_str}) -> {status} ({tc.duration_ms:.1f} ms)")
        if tc.name != "submit_evaluation":
            lines.append(f"           {tc.result_preview}")
    lines.extend(
        [
            "",
            "=== Final ScoreResult ===",
            f"Score: {r.score} ({r.tier})",
            f"Remote/Location: {r.location_remote}",
            f"Comp: {r.comp_range}",
            f"On-call: {r.on_call_flag}" + (f" — {r.on_call_evidence}" if r.on_call_evidence else ""),
            f"Summary: {r.fit_summary}",
        ]
    )
    if r.strengths:
        lines.append("Strengths:")
        lines.extend(f"  + {s}" for s in r.strengths)
    if r.gaps:
        lines.append("Gaps:")
        lines.extend(f"  - {g}" for g in r.gaps)
    if r.questions_to_ask:
        lines.append("Questions to Ask:")
        lines.extend(f"  ? {q}" for q in r.questions_to_ask)
    return "\n".join(lines)


class TraceJsonlWriter:
    """Context manager that streams TraceExportRecord objects to a JSONL file."""

    def __init__(self, out_path: Path, *, append: bool = False) -> None:
        self.out_path = Path(out_path)
        self.append = append
        self._fp: TextIO | None = None

    def __enter__(self) -> Self:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self.append else "w"
        self._fp = self.out_path.open(mode, encoding="utf-8")
        return self

    def write(self, record: TraceExportRecord) -> None:
        if self._fp is None:
            raise RuntimeError("TraceJsonlWriter must be used as a context manager.")
        self._fp.write(record.model_dump_json() + "\n")
        self._fp.flush()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None


def write_trace_jsonl(
    records: Sequence[TraceExportRecord],
    out_path: Path,
    *,
    append: bool = False,
) -> Path:
    """Write TraceExportRecord items as newline-delimited JSON and return the output path."""
    path = Path(out_path)
    with TraceJsonlWriter(path, append=append) as writer:
        for record in records:
            writer.write(record)
    return path
