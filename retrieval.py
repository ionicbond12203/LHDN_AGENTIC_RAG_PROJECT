"""Shared PDF retrieval: dense search, BM25 with RRF, and CPU reranking."""

import gc
import json
import re
from collections import Counter
from functools import lru_cache
from math import log1p

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import COLLECTION, INDEX, INFO, LABOUR_COLLECTION, LABOUR_INDEX, LABOUR_QUERY_TASK, QUERY_TASK, RERANKER, Corpus
from lm_studio import embed_question, embedding_client, ensure_model


BM25_TOKENS = re.compile(r"\d+(?:[./]\d+)+|[^\W_]+")
HYBRID_CANDIDATES = 10
RRF_CONSTANT = 60
APPRENTICESHIP_TERMS = re.compile(r"\bapprentice(?:s|ship)?\b|\bperantis(?:an)?\b|学徒|學徒", re.I)
MINIMUM_WAGE_TERMS = re.compile(
    r"\bminimum[-\s]+(?:wages?|pay)\b|\bgaji\s+minimum\b|最低(?:基本)?(?:工[资資]|薪[资資金水])|\bA\s?1748\b", re.I,
)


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


def labour_scope(law_id=None, page=None):
    if page is not None:
        if not law_id or page < 1:
            raise ValueError("A PDF page lookup needs a law ID and a positive physical page number.")
        return {"$and": [{"law_id": law_id}, {"page": page}]}
    return {"law_id": law_id} if law_id else None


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


def bm25_search(question: str, documents: list[Document], k: int) -> list[Document]:
    terms = set(BM25_TOKENS.findall(question.casefold()))
    if not documents or not terms:
        return []

    frequencies = [Counter(BM25_TOKENS.findall(doc.page_content.casefold())) for doc in documents]
    lengths = [sum(counts.values()) for counts in frequencies]
    average_length = sum(lengths) / len(documents)
    if not average_length:
        return []

    # BM25 uses document frequency and length statistics within the filtered collection.
    weights = {}
    for term in sorted(terms):
        document_frequency = sum(term in counts for counts in frequencies)
        if document_frequency:
            weights[term] = log1p((len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))

    k1, b = 1.2, 0.75
    scores = []
    for doc, counts, length in zip(documents, frequencies, lengths, strict=True):
        normalization = k1 * (1 - b + b * length / average_length)
        score = sum(weight * counts[term] * (k1 + 1) / (counts[term] + normalization)
                    for term, weight in weights.items() if term in counts)
        if score:
            scores.append((score, doc))
    scores.sort(key=lambda item: (-item[0], item[1].id or ""))
    return [doc for _, doc in scores[:k]]


def _search_index(question: str, k: int, scope: dict | None, *, hybrid: bool = False,
                  corpus: Corpus = "tax") -> list[Document]:
    """Caller holds model_slot throughout retrieval and any subsequent local generation."""
    if corpus == "labour":
        index, marker, collection, instruction = (
            LABOUR_INDEX, LABOUR_INDEX / "index.json", LABOUR_COLLECTION, LABOUR_QUERY_TASK,
        )
    else:
        index, marker, collection, instruction = INDEX, INFO, COLLECTION, QUERY_TASK
    command = f"uv run python ingest.py --corpus {corpus}"
    if not marker.exists():
        raise RuntimeError(f"Build the {corpus} index first with {command}.")
    info = json.loads(marker.read_text(encoding="utf-8"))
    key, instance = ensure_model("embedding")
    # A query must use the embedding configuration recorded when the PDF index was built.
    if key != info["model"] or instruction != info["instruction"]:
        raise RuntimeError(f"Embedding configuration changed. Run {command} --rebuild.")
    vector = embed_question(embedding_client(instance), question, instruction)
    if len(vector) != info["dimension"]:
        raise RuntimeError(f"Embedding dimension changed. Run {command} --rebuild.")
    # Search with the vector already created above. A missing collection signals an incomplete index.
    store = Chroma(collection_name=collection, persist_directory=str(index),
                   create_collection_if_not_exists=False)
    # Act A1748 uses "contract of service". Keep that amendment and the ministry's explanation
    # alongside rate passages for apprenticeship wage questions in English, Malay, or Chinese.
    if (corpus == "labour" and scope is None
            and APPRENTICESHIP_TERMS.search(question) and MINIMUM_WAGE_TERMS.search(question)):
        coverage = [
            doc
            for law_id in ("KESUMA_APPRENTICESHIP_2025", "ACT_A1748", "A1748_COMMENCEMENT_2025")
            for doc in store.similarity_search_by_vector(vector, k=1, filter={"law_id": law_id})
        ]
        # Page 8 also discusses the transition for small employers. Show the rate table
        # itself so the adjacent transition rules are not mistaken for apprenticeship criteria.
        rate_passages = store.similarity_search_by_vector(vector, k=2, filter=labour_scope("MIN_WAGES_2024", page=8))
        for doc in rate_passages:
            _, heading, table = doc.page_content.partition("Minimum Wages Rate")
            if heading:
                coverage.append(doc.model_copy(update={"page_content": heading + table}))
        # Keep eligibility, commencement, and the rate together through reranking.
        if len(coverage) == 4:
            return coverage[:k]

    if not hybrid:
        return store.similarity_search_by_vector(vector, k=k, filter=scope)

    candidate_count = max(k, HYBRID_CANDIDATES)
    dense = store.similarity_search_by_vector(vector, k=candidate_count, filter=scope)
    rows = store.get(where=scope, include=["documents", "metadatas"])
    chunks = [Document(id=chunk_id, page_content=content, metadata=metadata)
              for chunk_id, content, metadata in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True)]
    lexical = bm25_search(question, chunks, candidate_count)
    return _fuse_rankings(dense, lexical, k)


def _fuse_rankings(dense: list[Document], lexical: list[Document], k: int) -> list[Document]:
    # Counter breaks score ties by first occurrence, so process the dense ranking first.
    documents = {}
    scores = Counter()
    for ranking in (dense, lexical):
        for rank, doc in enumerate(ranking, start=1):
            documents.setdefault(doc.id, doc)
            scores[doc.id] += 1 / (RRF_CONSTANT + rank)
    return [documents[chunk_id] for chunk_id, _ in scores.most_common(k)]


def dense_search(question: str, k: int, pr_id: str | None = None, status: str = "active",
                 page: int | None = None, *, corpus: Corpus = "tax", law_id: str | None = None) -> list[Document]:
    scope = labour_scope(law_id, page) if corpus == "labour" else ruling_scope(question, pr_id, status, page)
    return _search_index(question, k, scope, corpus=corpus)


def hybrid_search(question: str, k: int, pr_id: str | None = None, status: str = "active",
                  page: int | None = None, *, corpus: Corpus = "tax", law_id: str | None = None) -> list[Document]:
    scope = labour_scope(law_id, page) if corpus == "labour" else ruling_scope(question, pr_id, status, page)
    return _search_index(question, k, scope, hybrid=True, corpus=corpus)


def retrieve(question: str, enhanced: bool = False, pr_id: str | None = None, status: str = "active",
             page: int | None = None, *, hybrid: bool = False, corpus: Corpus = "tax",
             law_id: str | None = None) -> list[Document]:
    search = hybrid_search if hybrid else dense_search
    documents = search(question, 10 if enhanced else 4, pr_id, status, page, corpus=corpus, law_id=law_id)
    return rerank(question, documents) if enhanced else documents


def pdf_sources(documents):
    # Keep the original chunk text and link directly to the cited physical PDF page.
    sources = []
    for doc in documents:
        meta = doc.metadata
        source = {"title": meta["title"], "page": meta["page"],
                  "url": f"{meta['source_url']}#page={meta['page']}", "text": doc.page_content}
        fields = ("law_id", "citation", "jurisdiction", "version_as_of", "effective_from") if "law_id" in meta else (
            "pr_id", "status", "issue_date", "superseded_by",
        )
        source.update({field: meta[field] for field in fields})
        sources.append(source)
    return sources


def passages(sources, limit=1100):
    # Limit each excerpt sent to the model. Source cards can still show the original text.
    lines = []
    for source in sources:
        label = source["title"]
        if "pr_id" in source:
            label = f"{source['pr_id']} p.{source['page']} ({source['status']}, issued {source['issue_date']})"
        elif "law_id" in source:
            label = f"{label} [{source['law_id']}] p.{source['page']} ({source['citation']}; {source['jurisdiction']})"
            if source["version_as_of"]:
                label += f", version as at {source['version_as_of']}"
            if source["effective_from"]:
                label += f", commencement: {source['effective_from']}"
        lines.append(f"{label}\n{source['text'][:limit]}")
    return "\n\n".join(lines)
