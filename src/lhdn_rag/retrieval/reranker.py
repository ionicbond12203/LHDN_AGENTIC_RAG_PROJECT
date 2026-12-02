import gc
from functools import lru_cache

from langchain_core.documents import Document

from lhdn_rag.config import RERANKER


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
