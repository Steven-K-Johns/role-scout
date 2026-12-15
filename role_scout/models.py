"""Data models and configuration loader for Role Scout."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class CompanyTarget(BaseModel):
    name: str
    ats: Literal["greenhouse", "lever", "ashby"]
    slug: str


class AggregatorTarget(BaseModel):
    type: Literal["remotive", "himalayas"]
    enabled: bool = True
    limit: int = 100
    search: str | None = None


class JobPosting(BaseModel):
    ats: Literal["greenhouse", "lever", "ashby", "remotive", "himalayas"]
    company: str
    external_id: str
    title: str
    location: str = ""
    url: str
    description_text: str = ""
    posted_at: str | None = None
    department: str | None = None

    @property
    def unique_key(self) -> tuple[str, str, str]:
        return (self.ats, self.company, self.external_id)


class ScoreResult(BaseModel):
    """Structured LLM scoring output for a single job posting."""

    score: int = Field(..., ge=0, le=100, description="Overall fit score from 0 to 100")
    tier: Literal["strong", "worth_a_look", "skip"] = Field(
        ...,
        description="Tier classification: strong (>=80), worth_a_look (65-79), or skip (<65)",
    )
    comp_range: str = Field(
        default="Not listed",
        description="Extracted compensation range from the posting, or 'Not listed'",
    )
    location_remote: str = Field(
        default="Not specified",
        description="Remote/hybrid/on-site status and location requirements extracted from the posting",
    )
    on_call_flag: bool = Field(
        default=False,
        description="True if the posting mentions on-call, pager duty, or after-hours/weekend rotation",
    )
    on_call_evidence: str = Field(
        default="",
        description="Short quote or note if on_call_flag is True, else empty string",
    )
    fit_summary: str = Field(
        ...,
        description="2-3 sentence summary explaining why this role does or does not fit the candidate",
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="3-5 concrete strengths matching candidate experience to this role",
    )
    gaps: list[str] = Field(
        default_factory=list,
        description="Honest gaps, missing requirements, or red flags for this role",
    )
    questions_to_ask: list[str] = Field(
        default_factory=list,
        description="2-4 sharp screening questions the candidate should ask a recruiter or hiring manager",
    )


class ToolCallRecord(BaseModel):
    """Single tool invocation captured in an agent trace."""

    step: int
    name: str
    args: dict = Field(default_factory=dict)
    result_preview: str = ""
    ok: bool = True
    duration_ms: float = 0.0


class AgentTrace(BaseModel):
    """Full execution trace for one Stage 2 agent evaluation."""

    model: str
    steps: int
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    saved_posting_path: str | None = None
    total_duration_ms: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    terminated_by: Literal["submit_evaluation", "forced_submit", "max_steps_error"] = "submit_evaluation"


class TraceExportRecord(BaseModel):
    """Single JSONL record capturing an evaluation's context, score result, and AgentTrace."""

    timestamp_utc: str
    source: Literal["inspect", "eval"]
    mode: Literal["agent", "single_shot"] = "agent"
    case_id: str | None = None
    company: str
    title: str
    location: str = ""
    url: str = ""
    result: ScoreResult | None = None
    trace: AgentTrace | None = None
    passed: bool | None = None
    error: str | None = None


class PathsConfig(BaseModel):
    resume: Path
    applications: Path
    profile: Path
    digest_dir: Path
    db: Path
    interesting_dir: Path | None = None
    resumes_dir: Path | None = None


class LLMConfig(BaseModel):
    provider: Literal["gemini", "claude", "ollama"] = "gemini"
    mode: Literal["single_shot", "agent"] = "single_shot"
    agent_max_steps: int = 8
    model: str = "gemini-2.5-flash"
    fallback_model: str | None = None
    fallback_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-3.5-flash-lite",
            "gemma-4-31b-it",
            "gemma-4-26b-a4b-it",
        ]
    )
    min_request_interval_sec: float = 0.0
    max_retries_per_step: int = 2
    claude_model: str = "claude-haiku-4-5"
    claude_fallback_model: str | None = "claude-sonnet-4-5"
    ollama_model: str = "qwen2.5:7b"
    max_jobs_per_run: int = 35

    def resolved_fallback_models(self) -> list[str]:
        """Return ordered, deduplicated fallback models (supporting legacy fallback_model)."""
        raw: list[str] = []
        if self.fallback_model:
            raw.append(self.fallback_model)
        raw.extend(self.fallback_models)
        seen: set[str] = {self.model}
        ordered: list[str] = []
        for m in raw:
            if m and m not in seen:
                seen.add(m)
                ordered.append(m)
        return ordered


class ScoringConfig(BaseModel):
    strong_threshold: int = 80
    worth_a_look_threshold: int = 65
    notify_min_score: int = 75


class FiltersConfig(BaseModel):
    title_include: list[str] = Field(default_factory=list)
    title_exclude: list[str] = Field(default_factory=list)
    location_include: list[str] = Field(default_factory=list)
    location_exclude: list[str] = Field(default_factory=list)


class AppConfig(BaseModel):
    paths: PathsConfig
    llm: LLMConfig = Field(default_factory=LLMConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    filters: FiltersConfig = Field(default_factory=FiltersConfig)
    companies: list[CompanyTarget] = Field(default_factory=list)
    aggregators: list[AggregatorTarget] = Field(default_factory=list)


def load_config(config_path: Path) -> AppConfig:
    """Load config.yaml and resolve relative paths against the config file directory."""
    config_path = config_path.resolve()
    base_dir = config_path.parent
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    paths_raw = raw.get("paths", {})
    resolved_paths = {}
    for key, val in paths_raw.items():
        p = Path(val)
        resolved_paths[key] = p if p.is_absolute() else (base_dir / p).resolve()
    if "interesting_dir" not in resolved_paths:
        resolved_paths["interesting_dir"] = (base_dir / "../Interesting Job Postings").resolve()
    if "resumes_dir" not in resolved_paths and "resume" in resolved_paths:
        resolved_paths["resumes_dir"] = resolved_paths["resume"].parent
    raw["paths"] = resolved_paths

    return AppConfig.model_validate(raw)
