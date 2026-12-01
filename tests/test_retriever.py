import csv
from dataclasses import replace

import pymupdf
import pytest
from langchain_core.embeddings import Embeddings

from src.config import ServiceError, Settings
from src.ingestion import build_index
from src.retriever import retrieve_documents


class FixtureEmbeddings(Embeddings):
    def __init__(self, settings):
        pass

    def embed_documents(self, texts):
        return [[1.0, 0.5] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.5]


def test_ingestion_persistence_and_version_filtering(tmp_path, monkeypatch):
    monkeypatch.setattr("src.ingestion.QwenEmbeddings", FixtureEmbeddings)
    monkeypatch.setattr("src.retriever.QwenEmbeddings", FixtureEmbeddings)
    settings = Settings(corpus_dir=tmp_path / "corpus", chroma_path=tmp_path / "index", embedding_model="fixture")
    raw = settings.corpus_dir / "data/raw/en"
    raw.mkdir(parents=True)
    ruling_ids = ("PR_2022_01", "PR_2021_01")
    rows = []
    for ruling, status in zip(ruling_ids, ("active", "superseded"), strict=True):
        rows.append({
            "pr_id": ruling, "lang": "en", "title": "Offline tax fixture", "topic": "test",
            "status": status, "superseded_by": "" if status == "active" else ruling_ids[0],
            "issue_date": f"{ruling[3:7]}-01-01", "url": "https://www.hasil.gov.my/fixture.pdf",
        })
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((60, 80), "Fixture PDF text for page-level indexing.")
            pdf.save(raw / f"{ruling}_en.pdf")
    with (settings.corpus_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = build_index(settings, ruling_ids, ("en",))
    assert manifest["chunks"] == 2
    assert manifest == build_index(settings, ruling_ids, ("en",))
    active = retrieve_documents(settings, "Fixture")
    assert [(item.pr_id, item.page) for item in active] == [(ruling_ids[0], 1)]
    assert active[0].url.endswith("#page=1") and active[0].distance == pytest.approx(0, abs=1e-6)
    historical = retrieve_documents(settings, "Fixture", status="superseded", pr_id=ruling_ids[1])
    assert len(historical) == 1 and historical[0].superseded_by == ruling_ids[0]
    assert not retrieve_documents(settings, "Fixture", language="bm")
    with pytest.raises(ServiceError, match="settings changed"):
        retrieve_documents(replace(settings, chunk_overlap=100), "Fixture")
