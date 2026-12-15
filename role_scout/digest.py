"""Daily Markdown digest generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from role_scout.models import JobPosting, ScoreResult, ScoringConfig


@dataclass
class ScoredJob:
    job: JobPosting
    result: ScoreResult


def _render_strong_card(item: ScoredJob) -> str:
    j, r = item.job, item.result
    on_call_line = (
        f"⚠️ **On-call flagged:** {r.on_call_evidence or 'Mentioned in posting'}"
        if r.on_call_flag
        else "No on-call mentioned"
    )
    lines = [
        f"### [{r.score}] {j.company} — {j.title}",
        f"- **Link:** {j.url}",
        f"- **Location:** {r.location_remote} (ATS: {j.location or 'Unspecified'})",
        f"- **Comp:** {r.comp_range}",
        f"- **On-call:** {on_call_line}",
        "",
        f"**Fit Summary:** {r.fit_summary}",
        "",
    ]
    if r.strengths:
        lines.append("**Strengths:**")
        lines.extend(f"- {s}" for s in r.strengths)
        lines.append("")
    if r.gaps:
        lines.append("**Gaps / Watch-outs:**")
        lines.extend(f"- {g}" for g in r.gaps)
        lines.append("")
    if r.questions_to_ask:
        lines.append("**Questions to Ask:**")
        lines.extend(f"- {q}" for q in r.questions_to_ask)
        lines.append("")
    lines.append("---")
    return "\n".join(lines)


def _render_compact_card(item: ScoredJob) -> str:
    j, r = item.job, item.result
    on_call_badge = " | ⚠️ On-call" if r.on_call_flag else ""
    gaps_inline = "; ".join(r.gaps[:3]) if r.gaps else "None noted"
    return "\n".join(
        [
            f"### [{r.score}] {j.company} — {j.title}",
            f"- **Link:** {j.url} | **Location:** {r.location_remote} | **Comp:** {r.comp_range}{on_call_badge}",
            f"- **Summary:** {r.fit_summary}",
            f"- **Key Gaps:** {gaps_inline}",
            "",
        ]
    )


def render_digest_markdown(
    *,
    digest_date: str,
    scored_jobs: list[ScoredJob],
    scoring_cfg: ScoringConfig,
    companies_scanned: int,
    fetched_count: int,
    new_count: int,
    filtered_out_count: int,
    errors: list[str],
    provider: str,
    model: str,
) -> str:
    ordered = sorted(scored_jobs, key=lambda x: x.result.score, reverse=True)
    strong = [x for x in ordered if x.result.score >= scoring_cfg.strong_threshold]
    worth = [
        x
        for x in ordered
        if scoring_cfg.worth_a_look_threshold <= x.result.score < scoring_cfg.strong_threshold
    ]
    skipped = [x for x in ordered if x.result.score < scoring_cfg.worth_a_look_threshold]

    parts: list[str] = [
        f"# Role Scout Digest — {digest_date}",
        "",
        (
            f"**Summary:** {len(strong)} strong ({scoring_cfg.strong_threshold}+) · "
            f"{len(worth)} worth a look ({scoring_cfg.worth_a_look_threshold}–{scoring_cfg.strong_threshold - 1}) · "
            f"{len(skipped)} skipped (<{scoring_cfg.worth_a_look_threshold})"
        ),
        "",
    ]

    if strong:
        parts.append(f"## Strong Matches ({scoring_cfg.strong_threshold}+)")
        parts.append("")
        parts.extend(_render_strong_card(item) for item in strong)
    else:
        parts.append(f"## Strong Matches ({scoring_cfg.strong_threshold}+)")
        parts.append("")
        parts.append("_No new strong matches today._")
        parts.append("")

    if worth:
        parts.append(
            f"## Worth a Look ({scoring_cfg.worth_a_look_threshold}–{scoring_cfg.strong_threshold - 1})"
        )
        parts.append("")
        parts.extend(_render_compact_card(item) for item in worth)

    if skipped:
        parts.append(f"## Scored & Skipped (<{scoring_cfg.worth_a_look_threshold})")
        parts.append("")
        parts.append("| Score | Company | Role | Location | Reason |")
        parts.append("|---:|---|---|---|---|")
        for item in skipped:
            j, r = item.job, item.result
            reason = r.fit_summary.replace("|", "/").replace("\n", " ")
            parts.append(f"| {r.score} | {j.company} | [{j.title}]({j.url}) | {r.location_remote} | {reason} |")
        parts.append("")

    parts.extend(
        [
            "## Run Stats",
            f"- **LLM:** `{provider}` / `{model}`",
            f"- **Companies scanned:** {companies_scanned}",
            f"- **Total active postings fetched:** {fetched_count}",
            f"- **New postings discovered:** {new_count}",
            f"- **Dropped by Stage 1 filters / dedup:** {filtered_out_count}",
            f"- **Scored by LLM:** {len(scored_jobs)}",
        ]
    )
    if errors:
        parts.append("")
        parts.append("### Fetch / Scoring Warnings")
        parts.extend(f"- {err}" for err in errors)

    return "\n".join(parts).strip() + "\n"


def write_digest(digest_dir: Path, digest_date: str, content: str) -> Path:
    digest_dir.mkdir(parents=True, exist_ok=True)
    out_path = digest_dir / f"{digest_date}.md"
    out_path.write_text(content, encoding="utf-8")
    return out_path
