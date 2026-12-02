import os
from urllib.parse import urlsplit

import httpx
from langchain.tools import tool

from lhdn_rag.retrieval.retriever import passages

DOMAINS = ["hasil.gov.my", "mof.gov.my"]


def official_url(url):
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        # The dot boundary allows official subdomains while excluding lookalike hostnames.
        return (parts.scheme == "https" and not parts.username and parts.port in (None, 443)
                and any(host == domain or host.endswith("." + domain) for domain in DOMAINS))
    except ValueError:
        return False


@tool(response_format="content_and_artifact")
def web_search(query: str):
    """Search official Malaysian tax websites for recent information or missing local evidence."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return "Tavily is unavailable. Configure TAVILY_API_KEY.", []
    try:
        # Request source snippets so Gemini can write its answer from the returned evidence.
        with httpx.Client(timeout=25) as client:
            response = client.post("https://api.tavily.com/search", headers={"Authorization": "Bearer " + key},
                                   json={"query": query, "include_domains": DOMAINS, "max_results": 3,
                                         "include_answer": False, "search_depth": "basic"})
    except httpx.RequestError:
        return "Tavily is unreachable.", []
    if response.is_error:
        return f"Tavily returned HTTP {response.status_code}.", []
    # Check each returned URL as well as asking Tavily to restrict the search domains.
    sources = [{"title": row["title"], "url": row["url"], "text": row["content"][:1500]}
               for row in response.json()["results"]
               if row.get("title") and row.get("content") and official_url(row.get("url", ""))]
    return passages(sources) or "No official web passages found.", sources
