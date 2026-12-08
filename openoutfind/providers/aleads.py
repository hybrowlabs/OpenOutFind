# openoutfind/providers/aleads.py
"""Discovery from A-Leads' advanced people search (GROW-688).

Contract (docs.a-leads.co/reference/post_advanced-search, read 8 Dec 2026 IST, and checked
against live responses with the Growth workspace key; no lead data is kept in this repo):

    POST https://api.a-leads.co/gateway/v1/search/advanced-search
    header    x-api-key: {A_LEADS_API_KEY}
    body      {"advanced_filters": {...}, "current_page": <n>, "search_type": "new"}
    response  {"message": {...}, "data": [<row>], "metaData": {"total_count": N, ...}}

**What was measured, not assumed** (live, 8 Dec 2026): a page is 25 rows and there is no
size parameter; ``metaData.total_count`` rides every page, so the count is free and arrives
in the same call (the docs spell the key ``meta_data``; the live API sends ``metaData``, and
both are read); a nonsense value in ``job_title``, ``categories_and_keywords`` and
``member_location_raw_address`` returns 0, so those filters steer; several entries in one
``job_title`` list OR (``["operations", "head"]`` returned more than ``["head"]``).

**Credits.** The docs say nothing about what a search costs and the API returns no balance
or credit header, so this client cannot prove a search is free. It never calls the
email, phone or reverse-lookup endpoints, which are the paid ones by their names, and a
row's ``email_found`` flag is not read. Whoever runs it should watch the A-Leads dashboard
on the first run.

**Paging.** The walk asks for ``limit`` rows at ``offset``; A-Leads pages by 25, so a
request is ``ceil`` of that many calls, in order. Rate limits are 200/minute, 600/hour and
6,000/day, and a 429 is retried with back-off, then typed.

**Title words.** Lead Finder's title is every word, any order. A-Leads' ``job_title`` ORs
its entries, so each word is its own entry (wider than asked) and the rows are filtered back
to those whose title holds every word (``_every_title_word``). The count is an upper bound.

**Refusals are typed, never silent**, as in ``leadocean``: 401/403 ``provider_auth``,
402 ``provider_out_of_credits``, 429 ``provider_rate_limited``; 400/404/405/410/422 are
``bad_config``.
"""
from __future__ import annotations

import logging
import threading
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from openoutfind.core.config import SiteConfig
from openoutfind.core.errors import ErrorType, OpenOutFindError
from openoutfind.enrichment.provider import ProviderUnavailable

logger = logging.getLogger(__name__)

SEARCH_URL = "https://api.a-leads.co/gateway/v1/search/advanced-search"
HTTP_TIMEOUT_S = 60
PAGE_ROWS = 25  # fixed by the API; there is no size parameter
# A search reaches 20 pages and no more: page 20 is answered 403 "You have reached the maximum
# limit of 20 pages" (seen live, 8 Dec 2026 IST), which equals ``viewable_leads_count: 500``.
MAX_PAGES = 20
REACHABLE_ROWS = MAX_PAGES * PAGE_ROWS
SEARCH_TYPE = "new"

_BAD_CONFIG_STATUSES = {400, 404, 405, 410, 422}

# ``Retry-After`` is deliberately not honoured: when the hourly cap (600) is spent A-Leads
# answers ``Retry-After: 941`` and urllib3 would sleep that long inside a worker thread with
# no output (seen live, 8 Dec 2026 IST). A short back-off, then a typed ``provider_rate_limited``.
_RETRY = Retry(total=3, backoff_factor=2, status_forcelist=(429,), allowed_methods=None,
               respect_retry_after_header=False, raise_on_status=False)

# Lead Finder's seniority vocabulary as A-Leads' ``member_management_level`` values. There is
# no A-Leads band for ``mid-level``, so a search that names it cannot be answered.
_LEVELS = {
    "owner": "Owner", "founder": "Founder", "c_suite": "C-Level", "partner": "Partner",
    "vp": "President/Vice President", "head": "Head", "director": "Director",
    "manager": "Manager", "senior": "Senior", "entry": "Specialist", "intern": "Intern",
}

# A-Leads' ``mapped_company_size`` buckets as (code, min employees, max employees).
_SIZES = ((1, 1, 1), (2, 2, 10), (3, 11, 50), (4, 51, 200), (5, 201, 500), (6, 501, 1000),
          (7, 1001, 5000), (8, 5001, 10000), (9, 10001, 10 ** 9))

# The free count is the same for every page of a search, so it is kept for the process.
_count_lock = threading.Lock()
_counts: dict[str, int | None] = {}


class ALeadsUnavailable(ProviderUnavailable):
    """A-Leads could not answer: refused, rate-limited or unreachable."""


def search(config: SiteConfig, filters: dict, limit: int, offset: int):
    """``limit`` rows from ``offset`` of one search; returns ``discovery.Fetched``.

    ``leads_found`` is ``total_count`` at offset 0, like the provider it stands in for.
    """
    from openoutfind.discovery import Fetched, Page

    started = time.monotonic()
    body = _filters_for(filters)
    if body is None:
        return Fetched(Page([], 0 if offset == 0 else None), time.monotonic() - started)

    first, last = offset // PAGE_ROWS, min((offset + limit - 1) // PAGE_ROWS, MAX_PAGES - 1)
    if first >= MAX_PAGES:
        return Fetched(Page([], None), time.monotonic() - started)  # past the 500 reachable rows
    total = None
    records: list[dict] = []
    for page in range(first, last + 1):
        payload = _post(config, body, page)
        total = _total_of(payload)
        rows = [r for r in payload["data"] if isinstance(r, dict)]
        _remember_count(body, total)
        records.extend(rows)
        if len(rows) < PAGE_ROWS:
            break  # the last page of the search

    skip = offset - first * PAGE_ROWS
    wanted = records[skip:skip + limit]
    rows = _every_title_word([row for row in map(_row, wanted) if row], filters)
    if offset == 0 and wanted and not rows:
        # A-Leads ORs the title words, so its count is an upper bound; when none of the rows
        # it sent holds every word, a positive count with an empty page would read as a
        # transport artifact and the walk would fire the same search forever. Say "nobody
        # matches" so the walk marks it dead and moves on (seen live, 8 Dec 2026 IST:
        # ``founder quality`` counted 23,309 and matched none of the first 200 rows).
        total = 0
    if total is not None:
        total = min(total, REACHABLE_ROWS)  # the count the walk can actually page through
    return Fetched(Page(rows, total if offset == 0 else None), time.monotonic() - started)


def count(config: SiteConfig, filters: dict) -> int | None:
    """How many people match (cached for the process); a first page is fetched to learn it."""
    body = _filters_for(filters)
    if body is None:
        return 0
    key = _key(body)
    with _count_lock:
        if key in _counts:
            return _counts[key]
    total = _total_of(_post(config, body, 0))
    _remember_count(body, total)
    return total


# ── the search body ──────────────────────────────────────────────────────────

def _filters_for(filters: dict) -> dict | None:
    """A Lead Finder filter set as A-Leads ``advanced_filters``.

    ``None`` when A-Leads cannot answer it: a seniority it has no band for. That is "no
    people", not an error, and nothing is fetched.
    """
    out: dict = {}
    for key, spec in filters.items():
        values = _include(spec)
        if key == "lead_job_title" and values:
            out["job_title"] = sorted({word for value in values for word in value.split()})
            out["job_title_match_mode"] = "contains"
        elif key == "company_keywords" and values:
            out["categories_and_keywords"] = values
        elif key == "lead_seniority" and values:
            if any(v not in _LEVELS for v in values):
                logger.warning("a-leads: no management level for %s — search not run",
                               ", ".join(v for v in values if v not in _LEVELS))
                return None
            out["member_management_level"] = [_LEVELS[v] for v in values]
        elif key == "lead_location" and values:
            out["member_location_raw_address"] = values
    low, high = filters.get("company_headcount_min"), filters.get("company_headcount_max")
    if low is not None or high is not None:
        lo = int(low) if low is not None else 1
        hi = int(high) if high is not None else 10 ** 9
        out["mapped_company_size"] = [code for code, a, b in _SIZES if a <= hi and b >= lo]
    return out


def _include(spec) -> list[str]:
    if isinstance(spec, dict):
        return [str(v) for v in spec.get("include", []) if str(v).strip()]
    return []


def _every_title_word(rows: list[dict], filters: dict) -> list[dict]:
    """Keep the rows whose job title holds every word the search asked for, as Lead Finder
    would have matched it (any order, stopwords dropped)."""
    from openoutfind.core.pipeline import analyzers

    wanted = {word for value in _include(filters.get("lead_job_title"))
              for word in analyzers.query_title_words(value)}
    if not wanted:
        return rows
    return [row for row in rows
            if wanted <= analyzers.title_words(row.get("contact_job_title") or "")]


def _key(body: dict) -> str:
    import json

    return json.dumps(body, sort_keys=True)


def _remember_count(body: dict, total: int | None) -> None:
    with _count_lock:
        _counts[_key(body)] = total


def _total_of(payload: dict) -> int | None:
    meta = payload.get("metaData") or payload.get("meta_data") or {}
    total = meta.get("total_count")
    return int(total) if isinstance(total, (int, float)) else None


# ── the row ──────────────────────────────────────────────────────────────────

def _row(record: dict) -> dict | None:
    """One A-Leads person as a Lead Finder row.

    A record with no LinkedIn URL is dropped: the store keys a person on it. A-Leads sends
    no headline, and the store drops a row without one as a forgotten profile, so the
    profile summary stands in for it, and failing that the title at the company — both are
    the person's own words about their role. An empty value is left out, never stored as
    ``""``. ``email_found`` and the phone flag are not read.
    """
    url = str(record.get("member_linkedin_url") or "").strip()
    if not url:
        return None

    title = _text(record.get("job_title"))
    company = _text(record.get("company_name"))
    headline = _text(record.get("member_description")) or (
        f"{title} at {company}" if title and company else title)
    headcount = record.get("company_headcount")
    size = headcount if isinstance(headcount, int) and headcount > 0 else None

    row: dict = {
        "contact_linkedin_profile_url": url,
        "contact_full_name": record.get("member_full_name"),
        "contact_first_name": record.get("member_name_first"),
        "contact_last_name": record.get("member_name_last"),
        "contact_headline": headline,
        "contact_job_title": title,
        "contact_industry": record.get("industry"),
        "company_name": company,
        "company_domain": record.get("domain"),
        "company_industry": record.get("industry"),
        "company_keywords": record.get("categories_and_keywords"),
        "company_linkedin_url": record.get("company_linkedin_url"),
        "company_employees_range_start": size,
        "company_employees_range_end": size,
        "contact_location_country": record.get("member_location_country"),
        "member_id": record.get("member_id"),
    }
    parts = [p.strip() for p in str(record.get("member_location_raw_address") or "").split(",")
             if p.strip()]
    if len(parts) >= 3:
        row["contact_location_state"] = parts[-2]
    hq = [p.strip() for p in str(record.get("hq_location") or "").split(",") if p.strip()]
    if hq:
        row["company_head_quarters_city"] = hq[0]
        row["company_head_quarters_country"] = hq[-1]
    return {key: value for key, value in row.items() if value not in (None, "", [])}


def _text(value) -> str:
    return str(value).strip() if value is not None else ""


# ── transport ────────────────────────────────────────────────────────────────

def _said(response) -> str:
    """What a refusal's body says, short and on one line; the key is never in a response."""
    try:
        text = " ".join(str(response.text).split())
    except Exception:  # a body we cannot read is no reason to lose the refusal itself
        return "(no readable body)"
    return text[:200] or "(empty body)"


def _post(config: SiteConfig, advanced_filters: dict, page: int) -> dict:
    sent = {"advanced_filters": advanced_filters, "current_page": page,
            "search_type": SEARCH_TYPE}
    with requests.Session() as session:
        session.headers["x-api-key"] = config.aleads_api_key
        adapter = HTTPAdapter(max_retries=_RETRY)
        session.mount("https://", adapter)
        try:
            response = session.post(SEARCH_URL, json=sent, timeout=HTTP_TIMEOUT_S)
        except requests.exceptions.RetryError as exc:
            raise ALeadsUnavailable("A-Leads rate-limited this client through backed-off "
                                    "retries", ErrorType.PROVIDER_RATE_LIMITED) from exc
        except requests.RequestException as exc:
            raise ALeadsUnavailable(f"A-Leads unreachable: {type(exc).__name__}") from exc

    if response.status_code in (401, 403):
        raise ALeadsUnavailable(
            f"A-Leads rejected the API key ({response.status_code}): {_said(response)}",
            ErrorType.PROVIDER_AUTH)
    if response.status_code == 402:
        raise ALeadsUnavailable("A-Leads credits are exhausted (402)",
                                ErrorType.PROVIDER_OUT_OF_CREDITS)
    if response.status_code == 429:
        raise ALeadsUnavailable("A-Leads is rate-limiting this client (429)",
                                ErrorType.PROVIDER_RATE_LIMITED)
    if response.status_code in _BAD_CONFIG_STATUSES:
        raise OpenOutFindError(
            ErrorType.BAD_CONFIG,
            f"A-Leads refused the search ({response.status_code}) at /advanced-search")
    if not response.ok:
        raise ALeadsUnavailable(f"A-Leads answered HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise ALeadsUnavailable("A-Leads returned a body that is not JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ALeadsUnavailable("A-Leads returned no 'data' list")
    return payload
