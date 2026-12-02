import json

from langchain_chroma import Chroma
from langchain_core.documents import Document

from lhdn_rag.config import COLLECTION, INDEX, INFO, QUERY_TASK
from lhdn_rag.providers.lm_studio import embed_question, embedding_client, ensure_model
from lhdn_rag.retrieval.filters import ruling_scope
from lhdn_rag.retrieval.reranker import rerank


def dense_search(question: str, k: int, pr_id: str | None = None, status: str = "active",
                 page: int | None = None) -> list[Document]:
    """Caller holds model_slot throughout retrieval and any subsequent local generation."""
    if not INFO.exists():
        raise RuntimeError("Build the 8B index first with uv run python scripts/ingest.py.")
    info = json.loads(INFO.read_text(encoding="utf-8"))
    key, instance = ensure_model("embedding")
    # A query must use the embedding configuration recorded when the PDF index was built.
    if key != info["model"] or QUERY_TASK != info["instruction"]:
        raise RuntimeError("Embedding configuration changed. Rebuild the 8B index.")
    vector = embed_question(embedding_client(instance), question)
    if len(vector) != info["dimension"]:
        raise RuntimeError("Embedding dimension changed. Rebuild the 8B index.")
    # Search with the vector already created above. A missing collection signals an incomplete index.
    store = Chroma(collection_name=COLLECTION, persist_directory=str(INDEX),
                   create_collection_if_not_exists=False)
    return store.similarity_search_by_vector(vector, k=k, filter=ruling_scope(question, pr_id, status, page))


def retrieve(question: str, enhanced: bool = False, pr_id: str | None = None, status: str = "active",
             page: int | None = None) -> list[Document]:
    # Baseline returns four chunks directly. Reranking scores ten candidates and keeps four.
    documents = dense_search(question, 10 if enhanced else 4, pr_id, status, page)
    return rerank(question, documents) if enhanced else documents


def pdf_sources(documents):
    # Keep the original chunk text and link directly to the cited physical PDF page.
    sources = []
    for doc in documents:
        meta = doc.metadata
        sources.append({"title": meta["title"], "pr_id": meta["pr_id"], "page": meta["page"],
                        "status": meta["status"], "issue_date": meta["issue_date"],
                        "superseded_by": meta["superseded_by"],
                        "url": f"{meta['source_url']}#page={meta['page']}", "text": doc.page_content})
    return sources


def passages(sources, limit=1100):
    # Limit each excerpt sent to the model. Source cards can still show the original text.
    lines = []
    for source in sources:
        label = source["title"]
        if "pr_id" in source:
            label = f"{source['pr_id']} p.{source['page']} ({source['status']}, issued {source['issue_date']})"
        lines.append(f"{label}\n{source['text'][:limit]}")
    return "\n\n".join(lines)
