import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.config import Settings
from src.evidence import Evidence
from src.retriever import index_settings

APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.mark.parametrize(("provider", "key_name"), [("groq", "GROQ_API_KEY"), ("gemini", "GEMINI_API_KEY")])
def test_missing_services_and_clear_chat(tmp_path, monkeypatch, provider, key_name):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(key_name, "")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr("src.embeddings.embedding_service_status", lambda settings: "Offline fixture")
    app = AppTest.from_file(APP, default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "LHDN Tax Intelligence"
    assert key_name in app.info[0].value
    assert "No readable local index" in app.warning[0].value
    app.chat_input[0].set_value("How do Public Rulings work?").run()
    assert not app.exception and len(app.chat_message) == 2
    assert key_name in app.error[0].value
    next(button for button in app.button if button.label == "Clear conversation").click().run()
    assert not app.exception and not app.chat_message


def test_lookup_result_survives_rerun_with_multiple_chunks_on_same_page(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_MODEL", "fixture")
    monkeypatch.setattr("src.embeddings.embedding_service_status", lambda settings: "Offline fixture")
    document = {"pr_id": "PR_2026_05", "lang": "en", "status": "active"}
    manifest = {
        "settings": index_settings(Settings(embedding_model="fixture")),
        "documents": [document], "chunks": 2, "warnings": [],
    }
    (tmp_path / "index_manifest.json").write_text(json.dumps(manifest))
    sources = [
        Evidence(
            f"L-{number}", "local", "Same page", "https://www.hasil.gov.my/fixture.pdf#page=7",
            f"Passage {number}", pr_id=document["pr_id"], lang="en", page=7, status="active",
        )
        for number in (1, 2)
    ]
    monkeypatch.setattr("src.retriever.retrieve_documents", lambda *args, **kwargs: sources)
    app = AppTest.from_file(APP, default_timeout=15).run()
    app.text_input[0].set_value("Gifts under subsection 44(6)")
    next(button for button in app.button if button.label == "Search index").click().run()
    assert not app.exception and not app.error
    assert len(app.get("link_button")) == 2
    app.run()
    assert not app.exception and len(app.get("link_button")) == 2
