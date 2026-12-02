"""A dense search shared by both strategies, followed by optional CPU reranking."""
import gc
import json
import re
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from lm_studio import QUERY_TASK, ROOT, embed_question, embedding_client, ensure_model

INDEX = ROOT / "data/chroma_qwen8b"
INFO = INDEX / "index.json"
COLLECTION = "lhdn_qwen8b_en"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def named_ruling(text: str) -> str | None:
    match = re.search(r"\b(?:PR|public ruling)\s*(?:no\.?\s*)?(\d{1,2})\s*/\s*(\d{4})\b", text, re.I)
    if match:
        # Normalize citations such as PR 4/2024 to the ID stored in the index.
        return f"PR_{match[2]}_{int(match[1]):02d}"
    return None


def ruling_scope(question, pr_id=None, status="active", page=None):
    # A named edition may be superseded. An unqualified question searches active rulings.
    pr_id = pr_id or named_ruling(question)
    if page is not None:
        if not pr_id or page < 1:
            raise ValueError("A PDF page lookup needs a ruling ID and a positive physical page number.")
        return {"$and": [{"lang": "en"}, {"pr_id": pr_id}, {"page": page}]}
    if pr_id:
        return {"$and": [{"lang": "en"}, {"pr_id": pr_id}]}
    if status == "all":
        return {"lang": "en"}
    return {"$and": [{"lang": "en"}, {"status": status}]}


def dense_search(question: str, k: int, pr_id: str | None = None, status: str = "active",
                 page: int | None = None) -> list[Document]:
    """Caller holds model_slot throughout retrieval and any subsequent local generation."""
    if not INFO.exists():
        raise RuntimeError("Build the 8B index first with uv run python ingest.py.")
    info = json.loads(INFO.read_text(encoding="utf-8"))
    key, instance = ensure_model("embedding")
    if key != info["model"] or QUERY_TASK != info["instruction"]:
        raise RuntimeError("Embedding configuration changed. Rebuild the 8B index.")
    vector = embed_question(embedding_client(instance), question)
    if len(vector) != info["dimension"]:
        raise RuntimeError("Embedding dimension changed. Rebuild the 8B index.")
    # Search with the vector already created above. A missing collection signals an incomplete index.
    store = Chroma(collection_name=COLLECTION, persist_directory=str(INDEX),
                   create_collection_if_not_exists=False)
    return store.similarity_search_by_vector(vector, k=k, filter=ruling_scope(question, pr_id, status, page))


@lru_cache(maxsize=1)
def load_reranker():
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise RuntimeError("Install the CPU reranker with uv sync --extra rerank, or select Baseline RAG.") from None
    # The download command in the README caches this one model. Chat also works offline.
    return CrossEncoder(RERANKER, device="cpu", local_files_only=True, max_length=512)


def release_reranker():
    # Drop the cached CPU model and collect unused objects before local generation.
    load_reranker.cache_clear()
    gc.collect()


def rerank(question: str, documents: list[Document]) -> list[Document]:
    if not documents:
        return []
    model = load_reranker()
    # A cross-encoder reads the question and candidate together to score their relevance.
    pairs = [(question, doc.page_content) for doc in documents]
    scores = model.predict(pairs, batch_size=4, show_progress_bar=False)
    return [doc for _, doc in sorted(zip(scores, documents), key=lambda item: item[0], reverse=True)[:4]]


def retrieve(question: str, enhanced: bool = False, pr_id: str | None = None, status: str = "active",
             page: int | None = None) -> list[Document]:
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
