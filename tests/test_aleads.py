# tests/test_aleads.py
"""A-Leads' advanced people search as a discovery source (hybrowlabs fork, GROW-688).

Offline by construction: ``requests.Session`` is replaced by a fake that answers like the
live API did when it was probed on 8 Dec 2026 — 25 rows a page, ``metaData.total_count`` on
every page, ``x-api-key`` auth. Nothing here reaches a network, and no key is real.
"""
from unittest.mock import MagicMock, patch

import pytest
import requests

from openoutfind import providers
from openoutfind.core.config import SiteConfig, active_sources, variable_for
from openoutfind.core.errors import ErrorType, OpenOutFindError
from openoutfind.enrichment.provider import ProviderUnavailable
from openoutfind.providers import aleads


@pytest.fixture(autouse=True)
def _fresh_process_state():
    aleads._counts.clear()
    providers._totals.clear()
    yield
    aleads._counts.clear()
    providers._totals.clear()


def person(i, title="Head of Operations", url=True, **extra):
    record = {
        "member_id": f"m{i}", "member_full_name": f"P{i} Q{i}", "member_name_first": f"P{i}",
        "member_name_last": f"Q{i}", "job_title": title, "company_name": f"Co{i}",
        "domain": f"co{i}.com", "industry": "Medical Equipment Manufacturing",
        "company_headcount": 320, "categories_and_keywords": ["medical devices", "ce marking"],
        "company_linkedin_url": f"https://li/company/co{i}", "member_description": "",
        "member_location_country": "India",
        "member_location_raw_address": "Pune, Maharashtra, India",
        "hq_location": "Pune, Maharashtra, India", "email_found": False, **extra}
    if url:
        record["member_linkedin_url"] = f"https://li/in/p{i}"
    return record


class FakeALeads:
    """The vendor's search as a test double: ``total`` people, 25 a page. ``calls`` is every
    request body; ``titles`` overrides a row's title by index."""

    def __init__(self, total=100, status=200, raises=None, payload=None, key="metaData",
                 titles=None):
        self.total, self.status, self.raises, self.payload = total, status, raises, payload
        self.key, self.titles = key, titles or {}
        self.calls, self.headers, self.urls = [], [], []

    def __call__(self):
        session = MagicMock()
        session.__enter__.return_value = session
        headers = {}
        session.headers = headers
        session.post.side_effect = lambda url, json=None, timeout=None: self._post(
            url, json, headers)
        return session

    def _post(self, url, body, headers):
        self.urls.append(url)
        self.headers.append(dict(headers))
        self.calls.append(body)
        if self.raises:
            raise self.raises
        response = MagicMock()
        response.status_code = self.status
        response.ok = self.status < 400
        if self.payload is not None:
            response.json.return_value = self.payload
            return response
        start = body["current_page"] * 25
        stop = min(start + 25, self.total)
        response.json.return_value = {
            "message": {"status": "success"},
            "data": [person(i, **({"title": self.titles[i]} if i in self.titles else {}))
                     for i in range(start, stop)],
            self.key: {"total_count": self.total, "new_count": self.total}}
        return response


def configured(configure, **extra):
    return configure(discovery_provider="aleads", **extra)


@pytest.fixture
def config(configure, monkeypatch):
    monkeypatch.setenv(variable_for("aleads_api_key"), "al-key")
    return configure(discovery_provider="aleads")


def fetch(config, fake, filters=None, limit=200, offset=0):
    with patch("requests.Session", side_effect=lambda: fake()):
        return aleads.search(config, filters or {}, limit, offset).page


class TestTheRequestIsTheVendors:
    def test_it_posts_to_advanced_search_with_an_x_api_key_header(self, config):
        fake = FakeALeads(total=10)

        fetch(config, fake, limit=10)

        assert set(fake.urls) == {"https://api.a-leads.co/gateway/v1/search/advanced-search"}
        assert all(h["x-api-key"] == "al-key" for h in fake.headers)
        assert all(c["search_type"] == "new" for c in fake.calls)

    def test_the_key_is_read_from_a_leads_api_key_and_nothing_prefixed(self, monkeypatch,
                                                                       configure):
        monkeypatch.setenv("A_LEADS_API_KEY", "from-workspace")
        assert configure(discovery_provider="aleads").aleads_api_key == "from-workspace"
        assert variable_for("aleads_api_key") == "A_LEADS_API_KEY"

    def test_no_paid_endpoint_is_ever_named(self):
        source = open(aleads.__file__, encoding="utf-8").read().lower()
        for paid in ("find-email", "find-phone", "verify-email", "reverse"):
            assert f"/{paid}" not in source


class TestPaging:
    def test_a_page_of_200_is_eight_calls_of_25(self, config):
        fake = FakeALeads(total=1000)

        page = fetch(config, fake, limit=200, offset=0)

        assert [c["current_page"] for c in fake.calls] == list(range(8))
        assert len(page.leads) == 200

    def test_an_offset_starts_at_the_page_that_holds_it(self, config):
        fake = FakeALeads(total=1000)

        page = fetch(config, fake, limit=200, offset=200)

        assert [c["current_page"] for c in fake.calls] == list(range(8, 16))
        assert page.leads[0]["contact_full_name"] == "P200 Q200"
        assert page.leads_found is None  # the count is only reported at offset 0

    def test_the_count_is_total_count_at_offset_zero_in_the_same_call(self, config):
        fake = FakeALeads(total=447)

        page = fetch(config, fake, limit=25)

        assert page.leads_found == 447
        assert len(fake.calls) == 1

    def test_the_docs_spelling_of_the_meta_key_is_read_too(self, config):
        page = fetch(config, FakeALeads(total=7, key="meta_data"), limit=25)

        assert page.leads_found == 7

    def test_a_short_page_ends_the_search(self, config):
        fake = FakeALeads(total=30)

        page = fetch(config, fake, limit=200)

        assert len(fake.calls) == 2
        assert len(page.leads) == 30

    def test_a_search_never_asks_for_page_20_which_the_vendor_refuses(self, config):
        fake = FakeALeads(total=5_000_000)

        page = fetch(config, fake, limit=200, offset=400)

        assert [c["current_page"] for c in fake.calls] == list(range(16, 20))
        assert len(page.leads) == 100

    def test_an_offset_past_the_500_reachable_rows_is_an_empty_page_and_no_call(self, config):
        fake = FakeALeads(total=5_000_000)

        page = fetch(config, fake, limit=200, offset=600)

        assert fake.calls == [] and page.leads == [] and page.leads_found is None

    def test_the_count_is_what_can_be_paged_through(self, config):
        page = fetch(config, FakeALeads(total=5_424_869), limit=25)

        assert page.leads_found == 500

    def test_count_is_cached_for_the_process(self, config):
        fake = FakeALeads(total=40)
        with patch("requests.Session", side_effect=lambda: fake()):
            first = aleads.count(config, {})
            second = aleads.count(config, {})

        assert first == second == 40
        assert len(fake.calls) == 1


class TestFiltersAreTranslated:
    def sent(self, config, filters):
        fake = FakeALeads(total=1)
        fetch(config, fake, filters, limit=25)
        return fake.calls[0]["advanced_filters"]

    def test_title_words_are_one_entry_each_and_contains(self, config):
        f = self.sent(config, {"lead_job_title": {"include": ["head of operations"]}})

        assert f["job_title"] == ["head", "of", "operations"]
        assert f["job_title_match_mode"] == "contains"

    def test_company_tag_place_and_seniority(self, config):
        f = self.sent(config, {
            "company_keywords": {"include": ["medical devices"]},
            "lead_location": {"include": ["Maharashtra, India"]},
            "lead_seniority": {"include": ["c_suite", "vp"]}})

        assert f["categories_and_keywords"] == ["medical devices"]
        assert f["member_location_raw_address"] == ["Maharashtra, India"]
        assert f["member_management_level"] == ["C-Level", "President/Vice President"]

    def test_headcount_becomes_the_buckets_it_overlaps(self, config):
        f = self.sent(config, {"company_headcount_min": 100, "company_headcount_max": 1500})

        assert f["mapped_company_size"] == [4, 5, 6, 7]

    def test_an_unbounded_headcount_runs_to_the_top_bucket(self, config):
        f = self.sent(config, {"company_headcount_min": 5000})

        assert f["mapped_company_size"] == [7, 8, 9]

    def test_a_seniority_with_no_band_is_no_people_and_nothing_is_fetched(self, config):
        fake = FakeALeads(total=50)

        page = fetch(config, fake, {"lead_seniority": {"include": ["mid-level"]}})

        assert page.leads == [] and page.leads_found == 0
        assert fake.calls == []


class TestTitleWordsAreEveryWord:
    def test_rows_missing_a_word_are_dropped(self, config):
        fake = FakeALeads(total=3, titles={0: "Head of Operations", 1: "Head of Sales",
                                           2: "Operations Head"})

        page = fetch(config, fake, {"lead_job_title": {"include": ["operations", "head"]}},
                     limit=25)

        assert sorted(r["contact_job_title"] for r in page.leads) == [
            "Head of Operations", "Operations Head"]


    def test_a_page_where_no_row_holds_every_word_reads_as_no_one_not_as_an_artifact(self, config):
        fake = FakeALeads(total=100, titles={i: "Head of Sales" for i in range(100)})

        page = fetch(config, fake, {"lead_job_title": {"include": ["founder", "quality"]}},
                     limit=25)

        assert page.leads == [] and page.leads_found == 0


class TestTheRowIsMapped:
    def test_a_person_becomes_a_lead_finder_row(self, config):
        row = fetch(config, FakeALeads(total=1), limit=25).leads[0]

        assert row["contact_linkedin_profile_url"] == "https://li/in/p0"
        assert row["contact_full_name"] == "P0 Q0"
        assert row["contact_job_title"] == "Head of Operations"
        assert row["company_name"] == "Co0" and row["company_domain"] == "co0.com"
        assert row["company_keywords"] == ["medical devices", "ce marking"]
        assert row["company_employees_range_start"] == row["company_employees_range_end"] == 320
        assert row["contact_location_state"] == "Maharashtra"
        assert row["company_head_quarters_city"] == "Pune"
        assert row["company_head_quarters_country"] == "India"

    def test_with_no_summary_the_title_at_the_company_stands_in_for_a_headline(self, config):
        row = fetch(config, FakeALeads(total=1), limit=25).leads[0]

        assert row["contact_headline"] == "Head of Operations at Co0"

    def test_a_profile_summary_is_the_headline_when_there_is_one(self):
        row = aleads._row(person(1, member_description="Runs plant operations"))

        assert row["contact_headline"] == "Runs plant operations"

    def test_a_record_with_no_linkedin_url_is_dropped(self):
        assert aleads._row(person(1, url=False)) is None

    def test_empty_values_are_left_out_not_stored_blank(self):
        row = aleads._row(person(1, industry=None, categories_and_keywords=[]))

        assert "contact_industry" not in row and "company_keywords" not in row

    def test_the_email_flag_is_not_carried(self):
        row = aleads._row(person(1, email_found=True))

        assert not any("email" in key for key in row)


class TestRefusalsAreTyped:
    @pytest.mark.parametrize("status,kind", [
        (401, ErrorType.PROVIDER_AUTH), (403, ErrorType.PROVIDER_AUTH),
        (402, ErrorType.PROVIDER_OUT_OF_CREDITS), (429, ErrorType.PROVIDER_RATE_LIMITED)])
    def test_a_refusal_is_typed(self, config, status, kind):
        with pytest.raises(ProviderUnavailable) as caught:
            fetch(config, FakeALeads(status=status))

        assert caught.value.error_type == kind

    @pytest.mark.parametrize("status", [400, 404, 405, 410, 422])
    def test_a_wrong_request_is_bad_config_not_an_outage(self, config, status):
        with pytest.raises(OpenOutFindError) as caught:
            fetch(config, FakeALeads(status=status))

        assert caught.value.error_type == ErrorType.BAD_CONFIG

    def test_an_unreachable_host_is_an_outage(self, config):
        with pytest.raises(ProviderUnavailable):
            fetch(config, FakeALeads(raises=requests.ConnectionError("down")))

    def test_a_body_with_no_data_list_is_an_outage(self, config):
        with pytest.raises(ProviderUnavailable):
            fetch(config, FakeALeads(payload={"message": {}}))


class TestTheSeam:
    def test_aleads_is_in_the_default_and_replaces_lead_finder(self, configure, monkeypatch):
        monkeypatch.delenv(variable_for("discovery_provider"))
        monkeypatch.setenv("A_LEADS_API_KEY", "al-key")
        monkeypatch.setenv(variable_for("bettercontact_api_key"), "bc-key")
        config = SiteConfig.load()

        assert active_sources(config) == ("aleads",)

    def test_lead_finder_is_still_selectable_by_name(self, configure):
        config = configure(discovery_provider="leadfinder", bettercontact_api_key="bc-key")

        assert active_sources(config) == ("bettercontact",)

    def test_a_dash_name_is_accepted(self, configure, monkeypatch):
        monkeypatch.setenv("A_LEADS_API_KEY", "al-key")
        config = configure(discovery_provider="a-leads")

        assert active_sources(config) == ("aleads",)

    def test_a_missing_key_is_named_in_readiness(self, configure):
        from openoutfind.core.config import required_discovery_fields

        config = configure(discovery_provider="aleads")

        assert required_discovery_fields(config) == ("aleads_api_key",)

    def test_providers_search_routes_a_lone_aleads_source_to_it(self, config):
        fake = FakeALeads(total=3)
        with patch("requests.Session", side_effect=lambda: fake()):
            page = providers.search(config, {}, 25, 0, first_poll_s=1.5).page

        assert len(page.leads) == 3 and page.leads_found == 3

    def test_the_label_names_it(self, config):
        assert providers.label(config) == "A-Leads"

    def test_the_upstream_hub_stays_shut_when_aleads_is_the_source(self, config):
        from openoutfind.contacts import service

        assert service.hub_enabled(config) is False
