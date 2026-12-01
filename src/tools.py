"""The agent's four tools and their source records."""

import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo

import httpx
from langchain.tools import tool
from langchain_core.tools import BaseTool

from src.config import PRIVATE_INPUT, ServiceError, Settings
from src.evidence import OFFICIAL_DOMAINS, Evidence, official_url
from src.retriever import retrieve_documents

MALAYSIA = ZoneInfo("Asia/Kuala_Lumpur")
MONEY = re.compile(r"[+-]?[0-9]{1,14}(?:\.[0-9]{1,2})?")
TAVILY_SEARCH = "https://api.tavily.com/search"
WEB_TERMS = re.compile(r"\w+(?:[-/]\w+)*")


def web_terms(text: str) -> set[str]:
    # Keep form and ruling codes such as e-BE and 7/2025 intact.
    return {word for word in WEB_TERMS.findall(text.lower()) if len(word) >= 3}


def web_evidence(items: list[dict], query: str, retrieved_at: str) -> list[Evidence]:
    """Select bounded passages from Tavily's extracted official page text."""
    terms = web_terms(query)
    evidence = {}
    for item in items[:3]:
        if not isinstance(item, dict):
            continue
        url, raw = item.get("url"), item.get("raw_content")
        if not isinstance(url, str) or not official_url(url) or not isinstance(raw, str):
            continue
        paragraphs = re.split(r"\n\s*\n", raw[:100_000])
        passages = []
        for paragraph in paragraphs:
            for start in range(0, len(paragraph), 850):
                part = paragraph[start:start + 1100].strip()
                if len(part) >= 60:
                    passages.append(part)
        if not passages:
            continue

        matches = [terms & web_terms(passage) for passage in passages]
        frequencies = Counter(term for terms_in_passage in matches for term in terms_in_passage)

        def relevance(index: int) -> float:
            return sum(1 / frequencies[term] for term in sorted(matches[index]))

        ranked = sorted(range(len(passages)), key=relevance, reverse=True)
        if not matches[ranked[0]]:
            continue
        identifiers = [term for term in frequencies if "-" in term or "/" in term]
        if identifiers:
            # Tables can contain the exact identifier but few of the surrounding search words.
            identifier = min(identifiers, key=lambda term: (frequencies[term], term))
            anchor = next(index for index, terms_in_passage in enumerate(matches) if identifier in terms_in_passage)
            ranked.remove(anchor)
            ranked.insert(0, anchor)
        excerpt = "\n\n".join(passages[index] for index in sorted(ranked[:2]) if matches[index])
        source_id = "W-" + hashlib.sha256(f"{url}\n{excerpt}".encode()).hexdigest()[:20]
        evidence[source_id] = Evidence(
            id=source_id, kind="web", title=str(item.get("title") or "Official source")[:240],
            url=url, excerpt=excerpt, retrieved_at=retrieved_at,
        )
    return list(evidence.values())


def search_official_web(settings: Settings, query: str) -> list[Evidence]:
    if not settings.tavily_api_key:
        raise ServiceError("Official web search is unavailable. Add TAVILY_API_KEY to .env.")
    if not query.strip() or len(query) > 1000:
        raise ServiceError("Enter a search query between 1 and 1,000 characters.")
    if PRIVATE_INPUT.search(query):
        raise ServiceError("Official web search accepts public keywords without email addresses or ID numbers.")
    # TavilySearch 0.2.18 does not bound its synchronous POST timeout.
    try:
        response = httpx.post(
            TAVILY_SEARCH, headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
            json={
                "query": query, "include_domains": list(OFFICIAL_DOMAINS),
                "include_raw_content": "text", "include_answer": False, "search_depth": "basic",
                "max_results": 3, "auto_parameters": False,
            },
            timeout=settings.tavily_timeout,
        )
        response.raise_for_status()
        result = response.json()
    except httpx.HTTPStatusError as error:
        raise ServiceError(f"Tavily search failed (HTTP {error.response.status_code}).") from None
    except (httpx.RequestError, ValueError):
        raise ServiceError("Tavily search timed out, was unreachable or returned an invalid response.") from None
    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
        raise ServiceError("Tavily returned an invalid search response.")
    return web_evidence(result["results"], query, datetime.now(MALAYSIA).isoformat())


@tool(response_format="content_and_artifact")
def get_current_time() -> tuple[str, dict]:
    """Get the current date and time in Asia/Kuala_Lumpur."""
    timestamp = datetime.now(MALAYSIA).isoformat(timespec="seconds")
    return timestamp, {"value": timestamp, "summary": timestamp}


@tool(response_format="content_and_artifact")
def calculate_total(amounts: list[str]) -> tuple[str, dict]:
    """Add 1 to 50 signed decimal MYR amounts such as '12.50'. Arithmetic only."""
    if not 1 <= len(amounts) <= 50 or not all(MONEY.fullmatch(amount) for amount in amounts):
        raise ServiceError("Use 1 to 50 finite decimal strings with up to two cents digits, without currency symbols.")
    total = format(sum(map(Decimal, amounts), Decimal("0")), ".2f")
    return f"RM {total}", {"value": total, "summary": f"Total RM {total}"}


def source_result(sources: list[Evidence]) -> tuple[str, dict]:
    # The full records stay in the artifact for validation and display.
    passages = []
    for source in sources:
        excerpt = "\n".join(" ".join(line.split()) for line in source.excerpt.splitlines() if line.strip())
        passage = {"id": source.id, "excerpt": excerpt}
        if source.kind == "local":
            passage.update(
                pr_id=source.pr_id, page=source.page, status=source.status, issue_date=source.issue_date,
            )
            if source.superseded_by:
                passage["superseded_by"] = source.superseded_by
        else:
            passage.update(title=source.title, url=source.url)
        passages.append(passage)
    content = json.dumps(passages, ensure_ascii=False, separators=(",", ":"))
    summary = f"{len(sources)} official passage(s)" if sources else "No usable official passages"
    return content, {"sources": sources, "summary": summary}


def build_tools(settings: Settings) -> list[BaseTool]:
    @tool(response_format="content_and_artifact")
    def search_tax_documents(
        query: str, language: Literal["en", "bm"] = "en",
        status: Literal["active", "superseded", "all"] = "active", pr_id: str | None = None,
    ) -> tuple[str, dict]:
        """Search indexed LHDN Public Rulings. Use English active rulings by default.

        Use status 'all' or 'superseded' for historical editions. To target a
        ruling, write its ID as PR_YYYY_NN. Do not infer the assessment year from that ID.
        """
        return source_result(retrieve_documents(
            settings, query, language=language, status=status, pr_id=pr_id,
        ))

    @tool(response_format="content_and_artifact")
    def web_search(query: str) -> tuple[str, dict]:
        """Search official Malaysian tax sources for current rules or missing local evidence."""
        return source_result(search_official_web(settings, query))

    return [search_tax_documents, web_search, get_current_time, calculate_total]
