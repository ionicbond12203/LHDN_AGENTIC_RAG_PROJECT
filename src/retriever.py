"""Open a published local index and retrieve page-level ruling evidence."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError
from langchain_chroma import Chroma

from src.config import ServiceError, Settings, load_settings
from src.embeddings import QUERY_INSTRUCTION, QwenEmbeddings
from src.evidence import Evidence

MANIFEST_FILENAME = "index_manifest.json"
INDEX_SCHEMA = 1


def index_settings(settings: Settings) -> dict:
    return {
        "schema": INDEX_SCHEMA,
        "model": settings.embedding_model,
        "embedding_base_url": settings.lm_studio_base_url.rstrip("/"),
        "query_instruction": QUERY_INSTRUCTION,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "distance": "cosine",
    }


def read_index_manifest(path: Path) -> dict:
    try:
        return json.loads((path / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ServiceError("No readable local index. Run python -m src.ingestion first.") from None


def local_chroma(settings: Settings):
    return chromadb.PersistentClient(
        path=settings.chroma_path, settings=ChromaSettings(anonymized_telemetry=False)
    )


def retrieve_documents(
    settings: Settings,
    query: str,
    *,
    language: Literal["en", "bm"] = "en",
    status: Literal["active", "superseded", "all"] = "active",
    pr_id: str | None = None,
) -> list[Evidence]:
    if not query.strip() or len(query) > 1000:
        raise ServiceError("Enter a search query between 1 and 1,000 characters.")
    manifest = read_index_manifest(settings.chroma_path)
    if manifest.get("settings") != index_settings(settings):
        raise ServiceError("Index settings changed. Run python -m src.ingestion to rebuild the index.")
    embeddings = QwenEmbeddings(settings)
    embeddings.dimension = manifest["dimension"]

    filters = [{"lang": language}]
    if status != "all":
        filters.append({"status": status})
    if pr_id:
        filters.append({"pr_id": pr_id})
    metadata_filter = {"$and": filters} if len(filters) > 1 else filters[0]

    try:
        store = Chroma(
            client=local_chroma(settings),
            collection_name=manifest["collection"],
            embedding_function=embeddings,
            create_collection_if_not_exists=False,
        )
        matches = store.similarity_search_with_score(query.strip(), k=settings.top_k, filter=metadata_filter)
    except ChromaError:
        raise ServiceError("Chroma could not search the published index. Check CHROMA_PATH or rebuild.") from None
    sources = []
    for document, distance in matches:
        meta = document.metadata
        sources.append(Evidence(
            id=f"L-{meta['chunk_id']}",
            kind="local",
            title=meta["title"],
            url=f"{meta['source_url']}#page={meta['page']}",
            excerpt=document.page_content,
            pr_id=meta["pr_id"],
            lang=meta["lang"],
            issue_date=meta["issue_date"],
            page=meta["page"],
            status=meta["status"],
            superseded_by=meta["superseded_by"],
            distance=distance,
        ))
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--language", choices=("en", "bm"), default="en")
    parser.add_argument("--status", choices=("active", "superseded", "all"), default="active")
    parser.add_argument("--pr-id")
    args = parser.parse_args()
    sources = retrieve_documents(
        load_settings(), args.query, language=args.language, status=args.status, pr_id=args.pr_id,
    )
    print(json.dumps([asdict(source) for source in sources], indent=2))


if __name__ == "__main__":
    try:
        main()
    except ServiceError as error:
        raise SystemExit(str(error)) from None
