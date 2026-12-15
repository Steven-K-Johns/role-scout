"""Stage 1.5 deterministic role-family clustering and company round-robin ordering."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from role_scout.models import JobPosting

_ROLE_NOUNS = (
    "architect",
    "engineer",
    "strategist",
    "manager",
    "cto",
    "consultant",
    "specialist",
    "lead",
    "developer",
    "director",
    "advocate",
)

_MANAGEMENT_PREFIX_RE = re.compile(
    r"^(?:sr\.?|senior|jr\.?|junior|staff|principal|lead|associate)?\s*"
    r"(?:manager|director|vp|vice president|avp|head|chief)\b",
    re.IGNORECASE,
)

_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "you",
        "your",
        "our",
        "are",
        "will",
        "that",
        "this",
        "from",
        "have",
        "has",
        "all",
        "not",
        "but",
        "can",
        "who",
        "what",
        "when",
        "where",
        "how",
        "why",
        "about",
        "into",
        "over",
        "more",
        "than",
        "such",
        "other",
        "their",
        "they",
        "them",
        "there",
        "been",
        "being",
        "were",
        "was",
        "its",
        "also",
        "work",
        "working",
        "role",
        "team",
        "teams",
        "including",
        "across",
        "within",
        "experience",
        "years",
        "ability",
        "strong",
        "skills",
    }
)


@dataclass
class RoleCluster:
    """A group of similar openings for the same role family at one company."""

    cluster_key: str
    company: str
    display_title: str
    representative: JobPosting
    openings: list[JobPosting]


def _normalize_whitespace_and_dashes(text: str) -> str:
    cleaned = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    cleaned = re.sub(r"\s*-\s*", " - ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _looks_like_role_prefix(prefix: str) -> bool:
    words = prefix.strip().split()
    if len(words) >= 2:
        return True
    lower = prefix.lower()
    return any(noun in lower for noun in _ROLE_NOUNS)


def _strip_trailing_parens(text: str) -> str:
    """Strip trailing parenthetical tags like '(FDE)', '(Retail)', '(US)' from a title."""
    result = text.strip()
    while True:
        updated = re.sub(r"\s*\([^()]*\)\s*$", "", result).strip()
        if updated == result or not updated:
            break
        result = updated
    return result


def _standardize_display_seniority(title: str) -> str:
    return re.sub(r"\bSr\.?(?=\s|$)", "Senior", title, flags=re.IGNORECASE).strip()


def normalize_role_title(title: str) -> tuple[str, str]:
    """Return ``(canonical_key, display_title)`` for a raw job title.

    Strips vertical/territory/location suffixes while preserving seniority and distinct
    role tracks (for example, ``Manager, Delivery Solutions Architects`` vs
    ``Delivery Solutions Architect``).
    """
    raw = _normalize_whitespace_and_dashes(title)
    if not raw:
        return "", ""

    # 1. Strip trailing pipe-delimited segments (` | East Coast | Remote`)
    if " | " in raw:
        raw = raw.split(" | ", 1)[0].strip()

    # 2. Strip trailing ` - ...` suffix when left side is a real role title
    working = raw
    if " - " in working:
        left, _ = working.split(" - ", 1)
        if _looks_like_role_prefix(left):
            working = left.strip()

    # 3. Strip trailing `, <suffix>` unless prefix is a management title (`Manager, ...`)
    if ", " in working:
        left_comma, _ = working.split(", ", 1)
        if left_comma.strip() and not _MANAGEMENT_PREFIX_RE.match(left_comma.strip()):
            working = left_comma.strip()

    # 4. Clean trailing parentheticals for display title, and all parentheticals for canonical
    display = _strip_trailing_parens(working)
    display = _standardize_display_seniority(display)
    display = re.sub(r"\s+", " ", display).strip(" -|,")

    canonical_source = re.sub(r"\([^()]*\)", " ", working)
    canonical = canonical_source.lower()
    canonical = re.sub(r"\bsr\.?(?=\s|$)", "senior", canonical)
    canonical = re.sub(r"\bjr\.?(?=\s|$)", "junior", canonical)
    canonical = re.sub(r"\s+", " ", canonical).strip(" -|,")

    if not display:
        display = _standardize_display_seniority(raw)
    if not canonical:
        canonical = raw.lower()

    return canonical, display


def make_cluster_key(company: str, canonical_title: str) -> str:
    """Build the deterministic cluster identifier for ``(company, canonical_title)``."""
    return f"{company.strip().lower()}::{canonical_title.strip().lower()}"


def _tokenize_jd(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
    return [t for t in tokens if t not in _STOP_WORDS]


def jd_similarity(text_a: str, text_b: str) -> float:
    """Compute Jaccard similarity over 2-word JD shingles.

    Returns ``1.0`` if either description has fewer than 20 content tokens so minimal
    or empty test fixtures cluster cleanly by title alone.
    """
    tokens_a = _tokenize_jd(text_a)
    tokens_b = _tokenize_jd(text_b)
    if len(tokens_a) < 20 or len(tokens_b) < 20:
        return 1.0

    shingles_a = {(tokens_a[i], tokens_a[i + 1]) for i in range(len(tokens_a) - 1)}
    shingles_b = {(tokens_b[i], tokens_b[i + 1]) for i in range(len(tokens_b) - 1)}
    if not shingles_a or not shingles_b:
        return 1.0

    union_size = len(shingles_a | shingles_b)
    if union_size == 0:
        return 1.0
    return len(shingles_a & shingles_b) / union_size


def pick_representative(openings: list[JobPosting]) -> JobPosting:
    """Choose the best representative posting from a cluster of openings."""
    if len(openings) == 1:
        return openings[0]

    def _score(job: JobPosting, idx: int) -> tuple[int, int, int, int, int, int]:
        loc = (job.location or "").strip().lower()
        is_remote = 1 if "remote" in loc else 0
        is_us = 1 if (loc in ("united states", "us", "usa") or "united states" in loc) else 0
        non_empty_jd = 1 if job.description_text.strip() else 0
        narrow_penalty = -loc.count(";")
        jd_len = len(job.description_text.strip())
        # Higher tuple wins; break ties by earlier index (-idx)
        return (is_remote, is_us, narrow_penalty, non_empty_jd, jd_len, -idx)

    best_idx = max(range(len(openings)), key=lambda i: _score(openings[i], i))
    return openings[best_idx]


def extract_variant_label(job: JobPosting, display_title: str) -> str:
    """Extract a concise vertical/territory differentiator for an opening card link."""
    raw = _normalize_whitespace_and_dashes(job.title)
    disp = _normalize_whitespace_and_dashes(display_title)

    # Check if raw starts with display_title (handling Sr. vs Senior)
    raw_std = _standardize_display_seniority(raw)
    if raw_std.lower().startswith(disp.lower()):
        remainder = raw_std[len(disp) :].strip()
        # Strip leading separator or outer parentheses
        remainder = re.sub(r"^(?:[-|,]\s*)+", "", remainder).strip()
        if remainder.startswith("(") and remainder.endswith(")") and remainder.count("(") == 1:
            remainder = remainder[1:-1].strip()
        if remainder:
            return remainder

    if " - " in raw:
        _, right = raw.split(" - ", 1)
        if right.strip():
            return right.strip()
    if " | " in raw:
        _, right = raw.split(" | ", 1)
        if right.strip():
            return right.strip()
    if ", " in raw and not _MANAGEMENT_PREFIX_RE.match(raw):
        _, right = raw.split(", ", 1)
        if right.strip():
            return right.strip()

    parens = re.findall(r"\(([^()]+)\)\s*$", raw)
    if parens:
        return parens[-1].strip()

    return job.title.strip() or display_title


def cluster_postings(
    postings: list[JobPosting],
    *,
    similarity_threshold: float = 0.55,
) -> list[RoleCluster]:
    """Group postings into role-family clusters by company, title, and JD similarity."""
    if not postings:
        return []

    buckets: dict[str, list[JobPosting]] = defaultdict(list)
    bucket_display: dict[str, str] = {}
    bucket_order: list[str] = []

    for job in postings:
        canonical, display = normalize_role_title(job.title)
        base_key = make_cluster_key(job.company, canonical)
        if base_key not in buckets:
            bucket_order.append(base_key)
            bucket_display[base_key] = display
        buckets[base_key].append(job)

    clusters: list[RoleCluster] = []
    for base_key in bucket_order:
        members = buckets[base_key]
        base_display = bucket_display[base_key]

        # Sub-cluster greedily within each title bucket using exact title match or JD similarity
        sub_clusters: list[list[JobPosting]] = []
        sub_titles: list[set[str]] = []

        for job in members:
            norm_full = _normalize_whitespace_and_dashes(job.title).lower()
            placed = False
            for idx, group in enumerate(sub_clusters):
                if norm_full in sub_titles[idx]:
                    group.append(job)
                    placed = True
                    break
                rep = group[0]
                if jd_similarity(job.description_text, rep.description_text) >= similarity_threshold:
                    group.append(job)
                    sub_titles[idx].add(norm_full)
                    placed = True
                    break
            if not placed:
                sub_clusters.append([job])
                sub_titles.append({norm_full})

        split_bucket = len(sub_clusters) > 1
        for sub_idx, sub_openings in enumerate(sub_clusters, start=1):
            rep = pick_representative(sub_openings)
            if split_bucket:
                key = base_key if sub_idx == 1 else f"{base_key}#{sub_idx}"
                # Use the representative's specific title if the bucket split across distinct tracks
                _, rep_display = normalize_role_title(rep.title)
                display = (
                    rep.title.strip()
                    if len({m.title.strip() for m in sub_openings}) == 1
                    else (rep.title.strip() if rep.title.strip() != rep_display else base_display)
                )
            else:
                key = base_key
                display = base_display

            clusters.append(
                RoleCluster(
                    cluster_key=key,
                    company=rep.company,
                    display_title=display,
                    representative=rep,
                    openings=sub_openings,
                )
            )

    return clusters


def interleave_by_company(clusters: list[RoleCluster]) -> list[RoleCluster]:
    """Interleave clusters round-robin across companies, preserving relative order."""
    if len(clusters) <= 1:
        return list(clusters)

    by_company: dict[str, list[RoleCluster]] = defaultdict(list)
    company_order: list[str] = []
    for cluster in clusters:
        key = cluster.company.strip().lower()
        if key not in by_company:
            company_order.append(key)
        by_company[key].append(cluster)

    result: list[RoleCluster] = []
    max_len = max(len(by_company[c]) for c in company_order)
    for round_idx in range(max_len):
        for comp in company_order:
            items = by_company[comp]
            if round_idx < len(items):
                result.append(items[round_idx])
    return result
