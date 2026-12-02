"""Build the selected demo index from reviewed official PDFs."""
import argparse
import csv
import hashlib
import json
import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_SIZE, COLLECTION, INDEX, INFO, LABOUR_COLLECTION, LABOUR_INDEX, LABOUR_LAWS,
    LABOUR_PDFS, LABOUR_QUERY_TASK, OVERLAP, QUERY_TASK, ROOT, RULINGS, Corpus,
)
from lm_studio import embed_question, embedding_client, ensure_model, model_slot


def validate_pdf(path, row):
    # Match the reviewed PDF bytes so the stored edition and page references stay valid.
    with path.open("rb") as pdf:
        if hashlib.file_digest(pdf, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Review the changed PDF at {path} before indexing.")


def load_pages(path, row):
    documents = PyMuPDFLoader(path, mode="page").load()
    selected_pages = {int(page) for page in row.get("index_pages", "").split()}
    if selected_pages and (min(selected_pages) < 1 or max(selected_pages) > len(documents)):
        raise ValueError(f"Review the page selection in the manifest for {path}.")
    for doc in documents:
        # The loader counts from zero. Store physical page numbers starting at one for citations.
        doc.metadata = {**row, "page": doc.metadata["page"] + 1}
    return [doc for doc in documents if doc.metadata["page"] in selected_pages] if selected_pages else documents


def load_chunks(corpus: Corpus = "tax"):
    if corpus == "labour":
        manifest, directory = LABOUR_LAWS, LABOUR_PDFS
    else:
        manifest = RULINGS
        directory = ROOT / os.getenv("CORPUS_DIR", "data/lhdn_corpus") / "data/raw/en"
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=OVERLAP)
    chunks = []
    pages = 0
    with manifest.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            filename = row["filename"] if corpus == "labour" else f"{row['pr_id']}_en.pdf"
            path = directory / filename
            validate_pdf(path, row)
            documents = load_pages(path, row)
            pages += len(documents)
            # Split each page independently so every chunk can cite a single physical page.
            chunks.extend(splitter.split_documents(documents))
    return chunks, pages


def build_index(rebuild=False, *, corpus: Corpus = "tax"):
    if corpus == "labour":
        index, marker, collection, instruction = (
            LABOUR_INDEX, LABOUR_INDEX / "index.json", LABOUR_COLLECTION, LABOUR_QUERY_TASK,
        )
        document_id, probe = "law_id", "Malaysian employment law"
    else:
        index, marker, collection, instruction = INDEX, INFO, COLLECTION, QUERY_TASK
        document_id, probe = "pr_id", "Malaysian Public Rulings"
    with model_slot():
        chunks, pages = load_chunks(corpus)
        key, instance = ensure_model("embedding")
        client = embedding_client(instance)
        # Record the vector length returned by the model for compatibility checks at query time.
        dimension = len(embed_question(client, probe, instruction))
        print(f"{key}: {dimension} dimensions, {pages} pages, {len(chunks)} chunks", flush=True)
        info = {"model": key, "dimension": dimension, "instruction": instruction,
                "chunk_size": CHUNK_SIZE, "overlap": OVERLAP, "chunks": len(chunks),
                "documents": len({d.metadata[document_id] for d in chunks}), "pages": pages}
        if corpus == "labour":
            info["manifest_sha256"] = hashlib.sha256(LABOUR_LAWS.read_bytes()).hexdigest()
        store = Chroma(collection_name=collection, persist_directory=str(index), embedding_function=client,
                       collection_configuration={"hnsw": {"space": "cosine"}})
        if marker.exists() and not rebuild:
            if json.loads(marker.read_text(encoding="utf-8")) == info and len(store.get(include=[])["ids"]) == len(chunks):
                print("Index already built. Use --rebuild after changing source data.")
                return
            raise RuntimeError(f"Index configuration differs. Run uv run python ingest.py --corpus {corpus} --rebuild.")
        marker.unlink(missing_ok=True)
        # A failed build has no completion marker. Start that collection afresh.
        store.reset_collection()
        # Chroma embeds the raw PDF text in small batches. Qwen's instruction is for queries.
        for start in range(0, len(chunks), 4):
            group = chunks[start:start + 4]
            store.add_documents(group, ids=[str(start + i) for i in range(len(group))])
            if start % 40 == 0:
                print(f"{start + len(group)}/{len(chunks)}", flush=True)
        if len(store.get(include=[])["ids"]) != len(chunks):
            raise RuntimeError("Incomplete Chroma collection. Rebuild before querying it.")
        # Publish the completion marker only after all expected chunks are present.
        marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print("Index ready.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("tax", "labour"), default="tax")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    build_index(args.rebuild, corpus=args.corpus)


if __name__ == "__main__":
    main()
