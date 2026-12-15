"""ATS fetchers dispatcher and slug discovery helper."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from role_scout.fetchers.aggregators import fetch_himalayas, fetch_remotive
from role_scout.fetchers.ashby import ASHBY_URL, fetch_ashby
from role_scout.fetchers.greenhouse import GREENHOUSE_URL, fetch_greenhouse
from role_scout.fetchers.lever import LEVER_URL, fetch_lever
from role_scout.models import AggregatorTarget, CompanyTarget, JobPosting

FETCHERS = {
    "greenhouse": fetch_greenhouse,
    "lever": fetch_lever,
    "ashby": fetch_ashby,
}

AGGREGATOR_FETCHERS = {
    "remotive": fetch_remotive,
    "himalayas": fetch_himalayas,
}


@dataclass
class FetchResult:
    postings: list[JobPosting]
    errors: list[str]


def fetch_all_companies(
    companies: list[CompanyTarget],
    aggregators: list[AggregatorTarget] | None = None,
    timeout: float = 15.0,
) -> FetchResult:
    """Fetch job postings across all configured companies and optional broad aggregators."""
    all_postings: list[JobPosting] = []
    errors: list[str] = []

    headers = {"User-Agent": "role-scout/0.1 (personal job search tool)"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for company in companies:
            fetcher = FETCHERS[company.ats]
            try:
                jobs = fetcher(company, client)
                all_postings.extend(jobs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{company.name} ({company.ats}/{company.slug}): {exc}")

        for agg in aggregators or []:
            if not agg.enabled:
                continue
            agg_fetcher = AGGREGATOR_FETCHERS[agg.type]
            try:
                jobs = agg_fetcher(agg, client)
                all_postings.extend(jobs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"aggregator/{agg.type}: {exc}")

    return FetchResult(postings=all_postings, errors=errors)


def discover_ats_slug(slug: str, timeout: float = 10.0) -> list[tuple[str, int]]:
    """Probe Greenhouse, Lever, and Ashby for a company slug. Returns [(ats, job_count)]."""
    matches: list[tuple[str, int]] = []
    probes = [
        ("greenhouse", GREENHOUSE_URL.format(slug=slug)),
        ("lever", LEVER_URL.format(slug=slug)),
        ("ashby", ASHBY_URL.format(slug=slug)),
    ]
    headers = {"User-Agent": "role-scout/0.1 (personal job search tool)"}
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for ats, url in probes:
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                if ats == "greenhouse" and isinstance(data, dict) and "jobs" in data:
                    matches.append((ats, len(data["jobs"])))
                elif ats == "lever" and isinstance(data, list) and len(data) > 0:
                    matches.append((ats, len(data)))
                elif ats == "ashby" and isinstance(data, dict) and "jobs" in data:
                    matches.append((ats, len(data["jobs"])))
            except Exception:  # noqa: BLE001, S112
                continue
    return matches
