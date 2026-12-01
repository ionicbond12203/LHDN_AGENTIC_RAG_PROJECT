import json
from datetime import datetime, timedelta

import httpx
import pytest

from src.config import ServiceError, Settings
from src.evidence import Evidence, official_url
from src.tools import calculate_total, get_current_time, search_official_web, source_result, web_evidence


def test_decimal_arithmetic():
    assert calculate_total.invoke({"amounts": ["1200.50", "350.25", "-0.15"]}) == "RM 1550.60"
    assert calculate_total.invoke({"amounts": ["0.10", "0.20"]}) == "RM 0.30"


@pytest.mark.parametrize("amounts", [[], ["NaN"], ["Infinity"], ["12.012"], ["1e8"], ["RM 10"]])
def test_invalid_decimal_amount(amounts):
    with pytest.raises(ServiceError):
        calculate_total.invoke({"amounts": amounts})


def test_malaysia_timezone():
    stamp = datetime.fromisoformat(get_current_time.invoke({}))
    assert stamp.utcoffset() == timedelta(hours=8)
    assert abs((datetime.now(stamp.tzinfo) - stamp).total_seconds()) < 5


@pytest.mark.parametrize("url, expected", [
    ("https://www.hasil.gov.my/a.pdf#page=5", True),
    ("https://budget.mof.gov.my/reliefs", True),
    ("https://hasil.gov.my.attacker.example/a", False),
    ("https://hasil.gov.my@attacker.example/a", False),
    ("http://www.hasil.gov.my/a", False),
    ("https://attacker.example/hasil.gov.my", False),
])
def test_allowed_url(url, expected):
    assert official_url(url) is expected


def test_web_requires_official_extracted_text():
    excerpt = "Approved donations appear in this official page excerpt, with its relevant context."
    sources = web_evidence([
        {"url": "https://www.hasil.gov.my/ruling", "raw_content": excerpt},
        {"url": "https://www.hasil.gov.my/snippet", "content": excerpt},
        {"url": "https://www.hasil.gov.my.example/ruling", "raw_content": excerpt},
    ], "approved donations", "date")
    assert len(sources) == 1
    assert sources[0].excerpt == excerpt
    assert sources[0].kind == "web"


def test_web_prioritizes_a_rare_form_code_over_repeated_boilerplate():
    common = "Return Form Filing Programme 2026 portal guidance for resident individuals."
    row = "Report code e-BE covers a resident individual without business income. The schedule gives 15 days."
    raw = "\n\n".join([common] * 4 + [row])
    sources = web_evidence([{
        "url": "https://www.hasil.gov.my/example.pdf", "raw_content": raw,
    }], "Return Form Filing Programme 2026 e-BE", "date")
    assert row in sources[0].excerpt


def test_web_keeps_the_first_form_row_when_later_passages_have_more_query_terms():
    row = "e-BE Resident Individuals Who Do Not Carry On Business. 30 April 2026, with 15 days."
    raw = "\n\n".join([
        row,
        "Return Form Filing Programme 2026. Guidance covers the online submission portal and credentials.",
        "Return Form Filing Programme 2026. See the appendix on forms for associations and trustees.",
        "Example e-BE screens are provided to explain how to navigate the electronic return form.",
    ])
    sources = web_evidence([{
        "url": "https://www.hasil.gov.my/example.pdf", "raw_content": raw,
    }], "Return Form Filing Programme 2026 e-BE", "date")
    assert row in sources[0].excerpt


def test_compact_retrieval_message_preserves_full_source_artifact():
    source = Evidence(
        "L-id", "local", "Display title", "https://www.hasil.gov.my/old.pdf#page=7",
        "First    line\n \nSecond line", pr_id="PR_2024_04", issue_date="2024-12-27", page=7,
        status="superseded", superseded_by="PR_2025_07", distance=0.123,
    )
    content, artifact = source_result([source])
    assert json.loads(content) == [{
        "id": source.id, "excerpt": "First line\nSecond line", "pr_id": source.pr_id,
        "page": 7, "status": "superseded", "issue_date": "2024-12-27", "superseded_by": "PR_2025_07",
    }]
    assert artifact["sources"] == [source]


def test_tavily_request_parameters_and_sanitized_rate_limit(monkeypatch):
    def request(url, *, headers, json, timeout):
        assert url == "https://api.tavily.com/search"
        assert headers["Authorization"] == "Bearer offline-key"
        assert json["include_domains"] == ["hasil.gov.my", "mof.gov.my"]
        assert json["max_results"] == 3 and json["include_raw_content"] == "text"
        assert timeout == 7
        return httpx.Response(429, request=httpx.Request("POST", url), text="private response")

    monkeypatch.setattr(httpx, "post", request)
    with pytest.raises(ServiceError, match=r"HTTP 429") as error:
        search_official_web(Settings(tavily_api_key="offline-key", tavily_timeout=7), "Filing dates")
    assert "private" not in str(error.value)
