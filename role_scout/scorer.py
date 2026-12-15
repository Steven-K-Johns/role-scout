"""Pluggable LLM scoring engine: Google Gemini (default), Anthropic Claude, and Ollama (local)."""

from __future__ import annotations

import os
from typing import Protocol

import anthropic
import httpx
from google import genai
from google.genai import types as genai_types

from role_scout.models import JobPosting, LLMConfig, ScoreResult

MAX_JD_CHARS = 18_000


class JobScorer(Protocol):
    provider_name: str
    model_name: str

    def score(
        self,
        job: JobPosting,
        *,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> ScoreResult: ...


def build_system_context(resume_text: str, profile_text: str) -> str:
    return (
        "You are a candid, calibrated technical career advisor evaluating job postings for a specific candidate.\n"
        "Score each posting strictly against the candidate's resume and scoring rubric below.\n"
        "Be honest about gaps and hard constraints defined in the rubric (such as schedule/on-call "
        "expectations, location/remote policy, compensation floor, or missing required technical depth).\n"
        "Never inflate scores to be polite.\n\n"
        "=== CANDIDATE RESUME ===\n"
        f"{resume_text.strip()}\n\n"
        "=== PREFERENCES & SCORING RUBRIC ===\n"
        f"{profile_text.strip()}\n"
    )


def format_openings_context(
    openings: list[JobPosting] | None = None,
    display_title: str | None = None,
    *,
    is_agent: bool = False,
) -> str:
    """Format multi-opening cluster metadata for LLM evaluation prompts."""
    if not openings or len(openings) <= 1:
        return ""
    family = display_title or openings[0].title
    lines = [
        "",
        f"Role Family: {family} ({len(openings)} similar openings at {openings[0].company})",
        "Openings in this cluster:",
    ]
    for opening in openings:
        loc = opening.location or "Not specified"
        lines.append(f"- {opening.title} | {loc} | {opening.url}")
    if is_agent:
        lines.append(
            "Note: Evaluate this role family once as a single idea. If it is a Strong Match, "
            "save at most ONE file to Interesting Job Postings/ named after the role family "
            "(not one per vertical/region)."
        )
    else:
        lines.append(
            "Note: Evaluate this role family once as a single idea covering these openings."
        )
    return "\n".join(lines) + "\n"


def build_job_prompt(
    job: JobPosting,
    *,
    openings: list[JobPosting] | None = None,
    display_title: str | None = None,
) -> str:
    jd = job.description_text.strip()
    if len(jd) > MAX_JD_CHARS:
        jd = jd[:MAX_JD_CHARS] + "\n...[truncated]"
    cluster_block = format_openings_context(openings, display_title, is_agent=False)
    return (
        "Evaluate the following job posting and call the `record_job_score` tool with your structured assessment.\n\n"
        f"Company: {job.company}\n"
        f"Title: {job.title}\n"
        f"Location: {job.location or 'Not specified'}\n"
        f"Department: {job.department or 'Not specified'}\n"
        f"URL: {job.url}\n"
        f"{cluster_block}\n"
        "=== JOB DESCRIPTION ===\n"
        f"{jd}\n"
    )


class GeminiScorer:
    """Scores jobs using Google Gemini API with native structured JSON output and model fallback."""

    provider_name = "gemini"

    def __init__(
        self,
        resume_text: str,
        profile_text: str,
        model: str = "gemini-2.5-flash",
        fallback_model: str | None = "gemini-2.5-flash-lite",
        api_key: str | None = None,
    ) -> None:
        self.model_name = model
        self.fallback_model = fallback_model
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to .env."
            )
        self.client = genai.Client(
            api_key=key,
            http_options=genai_types.HttpOptions(api_version="v1beta"),
        )
        self.system_context = build_system_context(resume_text, profile_text)

    def _call_model(self, model: str, user_prompt: str) -> ScoreResult:
        response = self.client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=self.system_context,
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=ScoreResult,
            ),
        )
        if not response.text:
            raise RuntimeError(f"Gemini model {model} returned empty response")
        return ScoreResult.model_validate_json(response.text)

    def score(
        self,
        job: JobPosting,
        *,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> ScoreResult:
        prompt = build_job_prompt(job, openings=openings, display_title=display_title)
        try:
            return self._call_model(self.model_name, prompt)
        except Exception as exc:  # noqa: BLE001
            if self.fallback_model and self.fallback_model != self.model_name:
                return self._call_model(self.fallback_model, prompt)
            raise exc


class ClaudeScorer:
    """Scores jobs using the Anthropic Messages API with prompt caching & forced tool-use."""

    provider_name = "claude"

    def __init__(
        self,
        resume_text: str,
        profile_text: str,
        model: str = "claude-haiku-4-5",
        fallback_model: str | None = "claude-sonnet-4-5",
        api_key: str | None = None,
    ) -> None:
        self.model_name = model
        self.fallback_model = fallback_model
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self.client = anthropic.Anthropic(api_key=key)
        self.system_context = build_system_context(resume_text, profile_text)
        self.tool_schema = {
            "name": "record_job_score",
            "description": "Record the structured fit score and analysis for a job posting.",
            "input_schema": ScoreResult.model_json_schema(),
        }

    def _call_model(self, model: str, user_prompt: str) -> ScoreResult:
        response = self.client.messages.create(
            model=model,
            max_tokens=1024,
            temperature=0.1,
            system=[
                {
                    "type": "text",
                    "text": self.system_context,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=[self.tool_schema],
            tool_choice={"type": "tool", "name": "record_job_score"},
            messages=[{"role": "user", "content": user_prompt}],
        )
        for block in response.content:
            if block.type == "tool_use" and block.name == "record_job_score":
                return ScoreResult.model_validate(block.input)
        raise RuntimeError(f"Claude model {model} did not return record_job_score tool output")

    def score(
        self,
        job: JobPosting,
        *,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> ScoreResult:
        prompt = build_job_prompt(job, openings=openings, display_title=display_title)
        try:
            return self._call_model(self.model_name, prompt)
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            if self.fallback_model and self.fallback_model != self.model_name:
                return self._call_model(self.fallback_model, prompt)
            raise exc


class OllamaScorer:
    """Scores jobs locally via Ollama's /api/chat structured JSON output."""

    provider_name = "ollama"

    def __init__(
        self,
        resume_text: str,
        profile_text: str,
        model: str = "qwen2.5:7b",
        host: str | None = None,
    ) -> None:
        self.model_name = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.system_context = build_system_context(resume_text, profile_text)

    def score(
        self,
        job: JobPosting,
        *,
        openings: list[JobPosting] | None = None,
        display_title: str | None = None,
    ) -> ScoreResult:
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": ScoreResult.model_json_schema(),
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": self.system_context},
                {
                    "role": "user",
                    "content": build_job_prompt(
                        job, openings=openings, display_title=display_title
                    ),
                },
            ],
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            return ScoreResult.model_validate_json(content)


def create_scorer(
    llm_cfg: LLMConfig,
    resume_text: str,
    profile_text: str,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> JobScorer:
    provider = provider_override or llm_cfg.provider
    if provider == "gemini":
        fallbacks = llm_cfg.resolved_fallback_models()
        return GeminiScorer(
            resume_text=resume_text,
            profile_text=profile_text,
            model=model_override or llm_cfg.model,
            fallback_model=fallbacks[0] if fallbacks else None,
        )
    if provider == "claude":
        return ClaudeScorer(
            resume_text=resume_text,
            profile_text=profile_text,
            model=model_override or llm_cfg.claude_model,
            fallback_model=llm_cfg.claude_fallback_model,
        )
    if provider == "ollama":
        return OllamaScorer(
            resume_text=resume_text,
            profile_text=profile_text,
            model=model_override or llm_cfg.ollama_model,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")
