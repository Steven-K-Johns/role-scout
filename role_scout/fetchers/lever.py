"""Lever public postings API fetcher."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

from role_scout.fetchers.html_utils import html_to_text
from role_scout.models import CompanyTarget, JobPosting

LEVER_URL = "https://api.lever.co/v0/postings/{slug}?mode=json"


def parse_lever_payload(company: CompanyTarget, data: list[dict]) -> list[JobPosting]:
    """Parse Lever JSON response into JobPosting objects."""
    postings: list[JobPosting] = []
    for item in data:
        job_id = str(item.get("id", "")).strip()
        title = (item.get("text") or "").strip()
        url = (item.get("hostedUrl") or item.get("applyUrl") or "").strip()
        if not job_id or not title or not url:
            continue

        cats = item.get("categories") or {}
        location = (cats.get("location") or "").strip()
        workplace_type = (item.get("workplaceType") or "").strip()
        if workplace_type and workplace_type.lower() not in location.lower():
            location = f"{location} ({workplace_type})".strip() if location else workplace_type

        department = cats.get("team") or cats.get("department")

        # Assemble description from plain/HTML fields + lists
        parts: list[str] = []
        if item.get("descriptionPlain"):
            parts.append(item["descriptionPlain"].strip())
        elif item.get("description"):
            parts.append(html_to_text(item["description"]))

        for section in item.get("lists") or []:
            heading = (section.get("text") or "").strip()
            content = html_to_text(section.get("content"))
            if heading:
                parts.append(f"\n{heading}\n{content}")
            elif content:
                parts.append(content)

        if item.get("additionalPlain"):
            parts.append(item["additionalPlain"].strip())
        elif item.get("additional"):
            parts.append(html_to_text(item["additional"]))

        created_ms = item.get("createdAt")
        posted_at = None
        if isinstance(created_ms, (int, float)):
            posted_at = datetime.fromtimestamp(created_ms / 1000, tz=timezone.utc).isoformat()

        postings.append(
            JobPosting(
                ats="lever",
                company=company.name,
                external_id=job_id,
                title=title,
                location=location,
                url=url,
                description_text="\n\n".join(p for p in parts if p),
                posted_at=posted_at,
                department=department,
            )
        )
    return postings


def fetch_lever(company: CompanyTarget, client: httpx.Client) -> list[JobPosting]:
    """Fetch all open jobs for a Lever board."""
    url = LEVER_URL.format(slug=company.slug)
    resp = client.get(url)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        return []
    return parse_lever_payload(company, payload)
