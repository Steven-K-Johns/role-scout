"""Stage 1 deterministic filtering and APPLICATIONS.md cross-checking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from role_scout.models import FiltersConfig, JobPosting

URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"']+")


@dataclass
class TrackedApplications:
    urls: set[str]
    company_roles: set[tuple[str, str]]


def _normalize_url(url: str) -> str:
    return url.strip().rstrip("/").lower()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def parse_applications_md(path: Path) -> TrackedApplications:
    """Extract posting URLs and (company, role) pairs from APPLICATIONS.md markdown tables."""
    urls: set[str] = set()
    company_roles: set[tuple[str, str]] = set()

    if not path.exists():
        return TrackedApplications(urls=urls, company_roles=company_roles)

    content = path.read_text(encoding="utf-8")
    for raw_url in URL_PATTERN.findall(content):
        urls.add(_normalize_url(raw_url))

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or stripped.startswith("|---"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 2:
            continue
        company, role = cells[0], cells[1]
        if company.lower() == "company" and role.lower() == "role":
            continue
        if company and role:
            company_roles.add((_normalize_text(company), _normalize_text(role)))

    return TrackedApplications(urls=urls, company_roles=company_roles)


def check_filter(
    job: JobPosting,
    filters: FiltersConfig,
    tracked: TrackedApplications | None = None,
) -> tuple[bool, str | None]:
    """Return (keep, reject_reason) for a job posting under Stage 1 deterministic rules."""
    # 1. Cross-check against APPLICATIONS.md
    if tracked is not None:
        norm_url = _normalize_url(job.url)
        if norm_url in tracked.urls:
            return False, "already_in_applications_url"
        pair = (_normalize_text(job.company), _normalize_text(job.title))
        if pair in tracked.company_roles:
            return False, "already_in_applications_role"

    # 2. Title exclude takes precedence
    title = job.title
    for pattern in filters.title_exclude:
        if re.search(pattern, title, re.IGNORECASE):
            return False, f"title_exclude:{pattern}"

    # 3. Title include: at least one must match (if configured)
    if filters.title_include and not any(
        re.search(pattern, title, re.IGNORECASE) for pattern in filters.title_include
    ):
        return False, "title_no_match"

    # 4. Location filter (only reject if location is explicitly provided and fails rules)
    loc = job.location.strip()
    if loc:
        # Check if an include pattern matches first (e.g. "Remote - US, UK" should pass if US/Remote is present)
        include_matched = (
            any(re.search(pattern, loc, re.IGNORECASE) for pattern in filters.location_include)
            if filters.location_include
            else True
        )
        exclude_matched = any(
            re.search(pattern, loc, re.IGNORECASE) for pattern in filters.location_exclude
        )
        if not include_matched:
            return False, f"location_no_include:{loc}"
        if exclude_matched and not re.search(
            r"\b(us|usa|u\.s\.|united states|north america)\b", loc, re.IGNORECASE
        ):
            return False, f"location_exclude:{loc}"

    return True, None
