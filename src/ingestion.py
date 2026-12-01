"""Index selected LHDN PDFs and publish the manifest after all chunks are stored."""

import argparse
import hashlib
import json
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import ServiceError, Settings, load_settings
from src.corpus import MVP_RULINGS, load_manifest, load_metadata, pdf_path
from src.embeddings import QwenEmbeddings
from src.evidence import official_url
from src.retriever import MANIFEST_FILENAME, index_settings, local_chroma


def load_documents(
    root: Path, ruling_ids: tuple[str, ...], languages: tuple[str, ...],
) -> tuple[list[Document], list[dict], list[str]]:
    manifest = load_manifest(root)
    metadata = load_metadata(root)
    available = {(row["pr_id"], row["lang"]) for row in manifest}
    unknown = set(ruling_ids) - {pr_id for pr_id, _ in available}
    if unknown:
        raise ServiceError(f"Unknown ruling ID(s): {', '.join(sorted(unknown))}.")

    documents, indexed, warnings = [], [], []
    for row in manifest:
        pr_id, lang = row["pr_id"], row["lang"]
        if pr_id not in ruling_ids or lang not in languages:
            continue
        label = f"{pr_id}/{lang}"
        path = pdf_path(root, row, metadata)
        if not path.is_file():
            warnings.append(f"{label}: PDF is missing.")
            continue
        if not official_url(row["url"]):
            warnings.append(f"{label}: invalid official source URL.")
            continue
        try:
            with path.open("rb") as file:
                if file.read(4) != b"%PDF":
                    warnings.append(f"{label}: file has no PDF signature.")
                    continue
                file.seek(0)
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            expected = metadata.get((pr_id, lang), {}).get("sha256")
            if expected and digest != expected:
                warnings.append(f"{label}: hash differs from corpus metadata. Verify this local PDF.")
                continue
            pages = PyMuPDFLoader(path, mode="page").load()
        except (OSError, ValueError, pymupdf.FileDataError) as error:
            warnings.append(f"{label}: extraction failed ({type(error).__name__}).")
            continue
        source = {
            "pr_id": pr_id, "lang": lang, "title": row["title"], "topic": row["topic"],
            "status": row["status"], "superseded_by": row["superseded_by"],
            "issue_date": row["issue_date"], "source_url": row["url"], "sha256": digest,
        }
        extracted = 0
        for page in pages:
            physical_page = page.metadata["page"] + 1
            if not page.page_content.strip():
                warnings.append(f"{label}: physical page {physical_page} has no extractable text.")
                continue
            documents.append(Document(
                page_content=page.page_content, metadata={**source, "page": physical_page},
            ))
            extracted += 1
        if extracted:
            indexed.append({**source, "pages": len(pages), "text_pages": extracted})
    return documents, indexed, warnings


def split_documents(pages: list[Document], settings: Settings) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap,
    )
    chunks = []
    for page in pages:
        for number, chunk in enumerate(splitter.split_documents([page])):
            meta = chunk.metadata
            identity = f"{meta['sha256']}|{meta['pr_id']}|{meta['lang']}|{meta['page']}|{number}"
            chunk.metadata["chunk_id"] = hashlib.sha256(identity.encode()).hexdigest()[:20]
            chunks.append(chunk)
    return chunks


def build_index(
    settings: Settings, ruling_ids: tuple[str, ...], languages: tuple[str, ...],
) -> dict:
    pages, sources, warnings = load_documents(settings.corpus_dir, ruling_ids, languages)
    for warning in warnings:
        print(f"WARNING: {warning}", flush=True)
    chunks = split_documents(pages, settings)
    if not chunks:
        raise ServiceError("No PDF text was available for the requested selection.")

    embeddings = QwenEmbeddings(settings)
    dimension = len(embeddings.embed_query("Malaysian individual income tax"))
    fingerprint = {
        "settings": index_settings(settings), "dimension": dimension, "documents": sources,
    }
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode())
    for chunk in chunks:
        digest.update(chunk.metadata["chunk_id"].encode())
        digest.update(hashlib.sha256(chunk.page_content.encode()).digest())
    name = f"lhdn-{digest.hexdigest()[:24]}"
    client = local_chroma(settings)
    store = Chroma(
        client=client, collection_name=name, embedding_function=embeddings,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )
    existing_ids = set(store.get(include=[])["ids"])
    missing = [chunk for chunk in chunks if chunk.metadata["chunk_id"] not in existing_ids]
    print(f"{name}: {len(chunks)} chunks, {len(missing)} to embed.", flush=True)
    for number, batch in enumerate(batched(missing, settings.embed_batch_size), start=1):
        store.add_documents(list(batch), ids=[chunk.metadata["chunk_id"] for chunk in batch])
        if number % 10 == 0:
            print(f"Embedded {min(number * settings.embed_batch_size, len(missing))}/{len(missing)}.", flush=True)
    if client.get_collection(name).count() != len(chunks):
        raise ServiceError("Stored chunk count differs from ingestion input. Index was not published.")
    manifest = {**fingerprint, "collection": name, "chunks": len(chunks), "warnings": warnings}
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=settings.chroma_path, suffix=".tmp", delete=False,
    ) as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
    staged = Path(file.name)
    try:
        staged.replace(settings.chroma_path / MANIFEST_FILENAME)
    finally:
        staged.unlink(missing_ok=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr-id", action="append", help="Index this ruling. Repeat to select several.")
    parser.add_argument("--language", action="append", choices=("en", "bm"))
    args = parser.parse_args()
    manifest = build_index(
        load_settings(), tuple(args.pr_id or MVP_RULINGS), tuple(args.language or ("en",)),
    )
    print(f"Published {manifest['chunks']} chunks from {len(manifest['documents'])} PDFs.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except ServiceError as error:
        raise SystemExit(str(error)) from None
