"""Build the demo index from the six reviewed English PDF editions."""
import argparse
import csv
import hashlib
import json
import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, COLLECTION, INDEX, INFO, OVERLAP, QUERY_TASK, ROOT, RULINGS
from lm_studio import embed_question, embedding_client, ensure_model, model_slot


def validate_pdf(path, row):
    # Match the reviewed PDF bytes so the stored edition and page references stay valid.
    with path.open("rb") as pdf:
        if hashlib.file_digest(pdf, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"Review the changed PDF for {row['pr_id']} before indexing.")


def load_pages(path, row):
    documents = PyMuPDFLoader(path, mode="page").load()
    for doc in documents:
        # The loader counts from zero. Store physical page numbers starting at one for citations.
        doc.metadata = {**row, "page": doc.metadata["page"] + 1}
    return documents


def load_chunks():
    corpus = ROOT / os.getenv("CORPUS_DIR", "data/lhdn_corpus")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=OVERLAP)
    chunks = []
    pages = 0
    with RULINGS.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            path = corpus / "data/raw/en" / f"{row['pr_id']}_en.pdf"
            validate_pdf(path, row)
            documents = load_pages(path, row)
            pages += len(documents)
            # Split each page independently so every chunk can cite a single physical page.
            chunks.extend(splitter.split_documents(documents))
    return chunks, pages


def build_index(rebuild=False):
    with model_slot():
        chunks, pages = load_chunks()
        key, instance = ensure_model("embedding")
        client = embedding_client(instance)
        # Record the vector length returned by the model for compatibility checks at query time.
        dimension = len(embed_question(client, "Malaysian Public Rulings"))
        print(f"{key}: {dimension} dimensions, {pages} pages, {len(chunks)} chunks", flush=True)
        info = {"model": key, "dimension": dimension, "instruction": QUERY_TASK,
                "chunk_size": CHUNK_SIZE, "overlap": OVERLAP, "chunks": len(chunks),
                "documents": len({d.metadata["pr_id"] for d in chunks}), "pages": pages}
        store = Chroma(collection_name=COLLECTION, persist_directory=str(INDEX), embedding_function=client,
                       collection_configuration={"hnsw": {"space": "cosine"}})
        if INFO.exists() and not rebuild:
            if json.loads(INFO.read_text()) == info and len(store.get(include=[])["ids"]) == len(chunks):
                print("Index already built. Use --rebuild after changing source data.")
                return
            raise RuntimeError("Index configuration differs. Run uv run python ingest.py --rebuild.")
        INFO.unlink(missing_ok=True)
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
        INFO.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print("Index ready.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    build_index(parser.parse_args().rebuild)


if __name__ == "__main__":
    main()
