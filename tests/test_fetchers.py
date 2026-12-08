"""Unit tests for Greenhouse, Lever, and Ashby payload parsers."""

from role_scout.fetchers.aggregators import parse_himalayas_payload, parse_remotive_payload
from role_scout.fetchers.ashby import parse_ashby_payload
from role_scout.fetchers.greenhouse import parse_greenhouse_payload
from role_scout.fetchers.lever import parse_lever_payload
from role_scout.models import CompanyTarget


def test_parse_greenhouse_payload() -> None:
    company = CompanyTarget(name="Acme Corp", ats="greenhouse", slug="acmecorp")
    payload = {
        "jobs": [
            {
                "id": 100001,
                "title": "Senior Backend Engineer",
                "absolute_url": "https://boards.greenhouse.io/acmecorp/jobs/100001",
                "location": {"name": "Remote - US"},
                "departments": [{"name": "Engineering"}],
                "content": "&lt;p&gt;Build &lt;b&gt;Python&lt;/b&gt; services.&lt;/p&gt;&lt;ul&gt;&lt;li&gt;PostgreSQL&lt;/li&gt;&lt;/ul&gt;",
                "updated_at": "2026-12-01T12:00:00Z",
            }
        ]
    }
    jobs = parse_greenhouse_payload(company, payload)
    assert len(jobs) == 1
    assert jobs[0].company == "Acme Corp"
    assert jobs[0].external_id == "100001"
    assert jobs[0].location == "Remote - US"
    assert "Build Python services." in jobs[0].description_text
    assert "- PostgreSQL" in jobs[0].description_text


def test_parse_lever_payload() -> None:
    company = CompanyTarget(name="Contoso", ats="lever", slug="contoso")
    payload = [
        {
            "id": "abc-123",
            "text": "Data Platform Engineer",
            "hostedUrl": "https://jobs.lever.co/contoso/abc-123",
            "workplaceType": "remote",
            "categories": {"location": "United States", "team": "Data Engineering"},
            "descriptionPlain": "Build reliable ingestion pipelines.",
            "lists": [{"text": "Requirements", "content": "<li>Kafka</li><li>Python</li>"}],
            "createdAt": 1733000000000,
        }
    ]
    jobs = parse_lever_payload(company, payload)
    assert len(jobs) == 1
    assert jobs[0].location == "United States (remote)"
    assert jobs[0].department == "Data Engineering"
    assert "Requirements" in jobs[0].description_text
    assert "- Kafka" in jobs[0].description_text


def test_parse_ashby_payload() -> None:
    company = CompanyTarget(name="Northwind", ats="ashby", slug="northwind")
    payload = {
        "jobs": [
            {
                "id": "job-99",
                "title": "Senior Backend Engineer",
                "jobUrl": "https://jobs.ashbyhq.com/northwind/job-99",
                "location": "US",
                "isRemote": True,
                "department": "Engineering",
                "descriptionPlain": "Build scalable backend APIs.",
                "compensation": {"compensationTierSummary": "$180K – $220K"},
                "publishedAt": "2026-12-02T00:00:00Z",
            }
        ]
    }
    jobs = parse_ashby_payload(company, payload)
    assert len(jobs) == 1
    assert jobs[0].location == "US (Remote)"
    assert "$180K – $220K" in jobs[0].description_text


def test_parse_remotive_and_himalayas_payloads() -> None:
    remotive_payload = {
        "jobs": [
            {
                "id": 42,
                "url": "https://remotive.com/remote-jobs/42",
                "title": "Senior Backend Engineer",
                "company_name": "Acme Data",
                "category": "Software Development",
                "publication_date": "2026-12-05T00:00:00",
                "candidate_required_location": "USA Only",
                "salary": "$180,000 - $210,000",
                "description": "<p>Python and PostgreSQL pipelines.</p>",
            }
        ]
    }
    r_jobs = parse_remotive_payload(remotive_payload)
    assert len(r_jobs) == 1
    assert r_jobs[0].ats == "remotive"
    assert r_jobs[0].location == "Remote - USA Only"
    assert "$180,000 - $210,000" in r_jobs[0].description_text

    himalayas_payload = {
        "jobs": [
            {
                "title": "Staff Data Platform Engineer",
                "companyName": "Nova Data",
                "minSalary": 175000,
                "maxSalary": 215000,
                "currency": "USD",
                "locationRestrictions": ["United States"],
                "parentCategories": ["Engineering"],
                "description": "<p>Build distributed data workflows.</p>",
                "pubDate": 1796483262,
                "applicationLink": "https://himalayas.app/companies/nova/jobs/data-platform",
                "guid": "https://himalayas.app/companies/nova/jobs/data-platform",
            }
        ]
    }
    h_jobs = parse_himalayas_payload(himalayas_payload)
    assert len(h_jobs) == 1
    assert h_jobs[0].ats == "himalayas"
    assert h_jobs[0].location == "Remote - United States"
    assert "USD 175000 - 215000" in h_jobs[0].description_text
