"""Greenhouse public job board API fetcher."""

from __future__ import annotations

import httpx

from role_scout.fetchers.html_utils import html_to_text
from role_scout.models import CompanyTarget, JobPosting

GREENHOUSE_URL = "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"


def parse_greenhouse_payload(company: CompanyTarget, data: dict) -> list[JobPosting]:
    """Parse Greenhouse JSON response into JobPosting objects."""
    postings: list[JobPosting] = []
    for item in data.get("jobs", []):
        job_id = str(item.get("id", "")).strip()
        title = (item.get("title") or "").strip()
        url = (item.get("absolute_url") or "").strip()
        if not job_id or not title or not url:
            continue

        loc_obj = item.get("location") or {}
        location = (loc_obj.get("name") or "").strip() if isinstance(loc_obj, dict) else str(loc_obj)

        depts = item.get("departments") or []
        department = depts[0].get("name") if depts and isinstance(depts[0], dict) else None

        description_text = html_to_text(item.get("content"))
        posted_at = item.get("updated_at") or item.get("first_published")

        postings.append(
            JobPosting(
                ats="greenhouse",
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


def fetch_greenhouse(company: CompanyTarget, client: httpx.Client) -> list[JobPosting]:
    """Fetch all open jobs for a Greenhouse board."""
    url = GREENHOUSE_URL.format(slug=company.slug)
    resp = client.get(url)
    resp.raise_for_status()
    return parse_greenhouse_payload(company, resp.json())
