"""Public remote-job aggregator fetchers (Remotive and Himalayas)."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from role_scout.fetchers.html_utils import html_to_text
from role_scout.models import AggregatorTarget, JobPosting

REMOTIVE_URL = "https://remotive.com/api/remote-jobs"
HIMALAYAS_URL = "https://himalayas.app/jobs/api"


def _ensure_remote_prefix(loc: str) -> str:
    cleaned = loc.strip()
    if not cleaned:
        return "Remote - Worldwide"
    if "remote" in cleaned.lower():
        return cleaned
    return f"Remote - {cleaned}"


def parse_remotive_payload(data: dict) -> list[JobPosting]:
    """Parse Remotive public API JSON into JobPosting objects."""
    postings: list[JobPosting] = []
    for item in data.get("jobs", []):
        job_id = str(item.get("id", "")).strip()
        title = (item.get("title") or "").strip()
        company = (item.get("company_name") or "").strip()
        url = (item.get("url") or "").strip()
        if not job_id or not title or not company or not url:
            continue

        loc = _ensure_remote_prefix(str(item.get("candidate_required_location") or ""))
        salary = (item.get("salary") or "").strip()
        desc = html_to_text(item.get("description"))
        if salary:
            desc = f"Listed Salary: {salary}\n\n{desc}"

        postings.append(
            JobPosting(
                ats="remotive",
                company=company,
                external_id=job_id,
                title=title,
                location=loc,
                url=url,
                description_text=desc,
                posted_at=item.get("publication_date"),
                department=item.get("category"),
            )
        )
    return postings


def fetch_remotive(target: AggregatorTarget, client: httpx.Client) -> list[JobPosting]:
    """Fetch remote jobs from Remotive's public JSON API."""
    params: dict[str, str | int] = {"limit": max(1, min(target.limit, 200))}
    if target.search:
        params["search"] = target.search
    resp = client.get(REMOTIVE_URL, params=params)
    resp.raise_for_status()
    return parse_remotive_payload(resp.json())


def parse_himalayas_payload(data: dict) -> list[JobPosting]:
    """Parse Himalayas public API JSON into JobPosting objects."""
    postings: list[JobPosting] = []
    for item in data.get("jobs", []):
        title = (item.get("title") or "").strip()
        company = (item.get("companyName") or "").strip()
        url = (item.get("applicationLink") or item.get("guid") or "").strip()
        job_id = str(item.get("guid") or url).strip()
        if not job_id or not title or not company or not url:
            continue

        restrictions = item.get("locationRestrictions") or []
        if isinstance(restrictions, list) and restrictions:
            loc = _ensure_remote_prefix(", ".join(str(x) for x in restrictions if x))
        else:
            loc = "Remote - Worldwide"

        min_sal = item.get("minSalary")
        max_sal = item.get("maxSalary")
        currency = item.get("currency") or "USD"
        salary_line = ""
        if min_sal or max_sal:
            salary_line = f"Listed Salary: {currency} {min_sal or '?'} - {max_sal or '?'}\n\n"

        desc = salary_line + html_to_text(item.get("description"))

        posted_at: str | None = None
        pub = item.get("pubDate")
        if isinstance(pub, (int, float)):
            try:
                posted_at = datetime.fromtimestamp(pub, tz=timezone.utc).isoformat()
            except (OverflowError, OSError, ValueError):
                posted_at = None

        cats = item.get("parentCategories") or item.get("categories") or []
        department = str(cats[0]) if isinstance(cats, list) and cats else None

        postings.append(
            JobPosting(
                ats="himalayas",
                company=company,
                external_id=job_id,
                title=title,
                location=loc,
                url=url,
                description_text=desc,
                posted_at=posted_at,
                department=department,
            )
        )
    return postings


def fetch_himalayas(target: AggregatorTarget, client: httpx.Client) -> list[JobPosting]:
    """Fetch remote jobs from Himalayas' public JSON API (paginating in chunks of 20)."""
    all_jobs: list[JobPosting] = []
    remaining = max(1, min(target.limit, 200))
    offset = 0
    while remaining > 0:
        page_size = min(20, remaining)
        resp = client.get(HIMALAYAS_URL, params={"limit": page_size, "offset": offset})
        resp.raise_for_status()
        batch = parse_himalayas_payload(resp.json())
        if not batch:
            break
        all_jobs.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
        remaining -= page_size
    return all_jobs
