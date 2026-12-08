## A-Leads discovery source (GROW-688)

Status: implemented on branch `grow-688-aleads-discovery`, stacked on the OPS-636 provider seam (PR 1). Owner decision (Chinmay, via Rez, 8 Dec 2026): use A-Leads, replacing BetterContact for discovery. No credit budget was given: searches only, no email lookup.

### Goal

Let `outfind find N` discover people from A-Leads' advanced search, with no change to the walk, the qualifier or the export.

### Contract (docs.a-leads.co, checked against live responses on 8 Dec 2026)

| Item | Value |
|---|---|
| Endpoint | `POST https://api.a-leads.co/gateway/v1/search/advanced-search` |
| Auth | `x-api-key` header (the docs say so; the key is read from `A_LEADS_API_KEY`) |
| Body | `{"advanced_filters": {...}, "current_page": n, "search_type": "new"}` |
| Page | 25 rows, fixed. No size or sort parameter |
| Count | `metaData.total_count` on every page (docs: `meta_data`). Free, same call |
| Reach | A search reaches 20 pages (500 rows): page index 20 is answered 403 "You have reached the maximum limit of 20 pages". The adapter never asks for it, reports the count as at most 500 and answers an offset past 500 with an empty page |
| Limits | 200/min, 600/hour, 6,000/day. 429 is retried three times with a short back-off, then typed; `Retry-After` is not honoured (the hourly cap answers 941 s and would hang a worker). At eight calls per 200-row search the hourly cap is about 75 searches. Seen live 8 Dec 2026 IST: a title count that is an upper bound with no row holding every word looped one search to the cap, so such a page now reads as "nobody matches" |
| Cost | Not documented. No balance endpoint and no credit header. Cannot be proven from the client |

Measured: a nonsense value in `job_title`, `categories_and_keywords` and `member_location_raw_address` returns 0 (the filters steer). Several `job_title` entries OR.

### Design

- `providers/aleads.py` is one more source behind the seam. It takes a Lead Finder filter set and returns Lead Finder rows and a count (`discovery.Fetched`).
- Filter map: `lead_job_title` to `job_title` (one entry per word, `contains`), `company_keywords` to `categories_and_keywords`, `lead_location` to `member_location_raw_address`, `lead_seniority` to `member_management_level`, headcount bounds to the `mapped_company_size` buckets they overlap.
- Title words: A-Leads ORs entries, Lead Finder needs every word. Rows are filtered back to every word locally, so the count is an upper bound.
- `mid-level` has no A-Leads band. A search that names it returns no people and fetches nothing.
- A 200-row walk page is eight calls (`offset // 25`). A short page ends the search.
- Row: LinkedIn URL is required (a record without one is dropped). A-Leads sends no headline, so the profile summary, else "title at company", is used. `email_found` and the phone flag are not read.
- Config: `aleads_api_key` from `A_LEADS_API_KEY` (not under `OPENOUTFIND_`, `config._ABSOLUTE`). Source name `aleads` (alias `a-leads`). Default becomes `dataset+leadocean+aleads`. `leadfinder` stays selectable.
- The upstream hub stays shut (it is open only when Lead Finder is the only source).

### Assumptions

1. A search is free. Not provable here; the first run must be checked on the A-Leads dashboard.
2. `member_location_raw_address` accepts "State, Country" and "Country" as substring matches (measured: "India" 848,732, "Maharashtra, India" 167,883 for title "head").
3. `search_type: "new"` returns the same rows as the others for an unsaved account. All three returned the same first page.

### Not in scope

Email, phone and reverse lookup. Bulk search. Company search. Saving leads.

### Tests

`tests/test_aleads.py` (39 tests, offline): request shape, paging, count, filter map, every-word filter, row map, typed refusals, seam and config, hub stays shut, no paid endpoint named.

### Performance findings

- A 200-row page is eight sequential calls, about 8 x (round trip). Calls are not parallel within a page; the walk already fires a round's pages from threads. 15 pages in a round is 120 calls, inside the 200/min limit but near it. If a run hits 429, lower the round size, not the back-off.
- The count is cached per search for the process, so a stream asks once.
- No query in a loop against a database was added.
