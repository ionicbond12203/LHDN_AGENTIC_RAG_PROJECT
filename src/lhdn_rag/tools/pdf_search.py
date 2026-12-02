from typing import Literal

import httpx
from langchain.tools import ToolRuntime, tool

from lhdn_rag.retrieval.retriever import passages, pdf_sources, retrieve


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
        docs = retrieve(query, runtime.context["enhanced"], edition, status, page)
    except (RuntimeError, httpx.RequestError) as error:
        return f"Local retrieval unavailable ({type(error).__name__}).", []
    # LangChain sends the first return value to Gemini and keeps the second for source display.
    sources = pdf_sources(docs)
    return passages(sources) or "No matching PDF passages.", sources
