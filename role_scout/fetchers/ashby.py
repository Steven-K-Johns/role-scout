"""Ashby public job board API fetcher."""

from __future__ import annotations

import httpx

from role_scout.fetchers.html_utils import html_to_text
from role_scout.models import CompanyTarget, JobPosting

ASHBY_URL = "https://api.ashbyhq.com/posting-api/job-board/{slug}"


def parse_ashby_payload(company: CompanyTarget, data: dict) -> list[JobPosting]:
    """Parse Ashby JSON response into JobPosting objects."""
    postings: list[JobPosting] = []
    for item in data.get("jobs", []):
        job_id = str(item.get("id", "")).strip()
        title = (item.get("title") or "").strip()
        url = (item.get("jobUrl") or item.get("applyUrl") or "").strip()
        if not job_id or not title or not url:
            continue

        location = (item.get("location") or "").strip()
        is_remote = item.get("isRemote")
        workplace_type = (item.get("workplaceType") or "").strip()
        if is_remote and "remote" not in location.lower():
            location = f"{location} (Remote)".strip() if location else "Remote"
        elif workplace_type and workplace_type.lower() not in location.lower():
            location = f"{location} ({workplace_type})".strip() if location else workplace_type

        department = item.get("department") or item.get("team")

        description_text = (item.get("descriptionPlain") or "").strip()
        if not description_text and item.get("descriptionHtml"):
            description_text = html_to_text(item.get("descriptionHtml"))

        # Append compensation summary if Ashby exposes it structurally
        comp = item.get("compensation")
        if isinstance(comp, dict) and comp.get("compensationTierSummary"):
            description_text = (
                f"Compensation: {comp['compensationTierSummary']}\n\n{description_text}"
            ).strip()

        posted_at = item.get("publishedAt")

        postings.append(
            JobPosting(
                ats="ashby",
                company=company.name,
                external_id=job_id,
                title=title,
                location=location,
                url=url,
                description_text=description_text,
                posted_at=posted_at,
                department=department,
            )
        )
    return postings


def fetch_ashby(company: CompanyTarget, client: httpx.Client) -> list[JobPosting]:
    """Fetch all open jobs for an Ashby board."""
    url = ASHBY_URL.format(slug=company.slug)
    resp = client.get(url)
    resp.raise_for_status()
    return parse_ashby_payload(company, resp.json())
