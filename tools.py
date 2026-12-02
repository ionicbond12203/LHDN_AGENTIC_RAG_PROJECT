"""Gemini tools for searching the PDF index and official sites."""

import os
from typing import Literal
from urllib.parse import urlsplit

import httpx
from langchain.tools import ToolRuntime, tool

from retrieval import passages, pdf_sources, retrieve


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


@tool(response_format="content_and_artifact")
def search_tax_documents(query: str, runtime: ToolRuntime[dict], pr_id: str = "",
                         status: Literal["active", "superseded", "all"] = "active",
                         page: int | None = None):
    """Find passages in English Public Rulings. Supply pr_id as PR_YYYY_NN.
    To reread a known physical PDF page, supply both pr_id and page.
    """
    try:
        # An edition named in the current question takes priority over the model's tool argument.
        edition = runtime.context.get("edition") or pr_id or None
        if page is not None and (not edition or page < 1):
            return "For a page lookup, supply the ruling ID and a positive physical PDF page.", []
        # The UI sets the retrieval strategy in the agent's runtime context.
        docs = retrieve(query, runtime.context["enhanced"], edition, status, page,
                        hybrid=runtime.context.get("hybrid", False))
    except (RuntimeError, httpx.RequestError) as error:
        return f"Local retrieval unavailable ({type(error).__name__}).", []
    # LangChain sends the first return value to Gemini and keeps the second for source display.
    sources = pdf_sources(docs)
    return passages(sources) or "No matching PDF passages.", sources
