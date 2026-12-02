# Flat modular architecture

Run the demo from the repository root. Each core Python module has one job.

| Module | Responsibility |
| --- | --- |
| `app.py` | Streamlit controls, chat history, answers and source cards |
| `history.py` | Save and reopen local conversations in SQLite |
| `agent.py` | Gemini setup, tool loop, recent conversation context and answer assembly |
| `rag.py` | Retrieve PDF evidence, switch to local Qwen, generate and unload |
| `retrieval.py` | Corpus selection, PDF filters, dense search, BM25 with reciprocal rank fusion, optional CPU reranking and source records |
| `tools.py` | Gemini's corpus-specific PDF search and official-domain Tavily search |
| `lm_studio.py` | Local model catalog, exclusive model lock, model switching and query embeddings |
| `prompts.py` | Grounding instructions for both answer flows and Gemini's tool instructions |
| `ingest.py` | Validate and chunk the reviewed PDFs, then build the selected Chroma index |
| `evaluate.py` | Compare retrieval strategies against labelled PDF pages |
| `config.py` | Project-relative paths, shared settings and the `Answer` type |

Start in `app.py` and follow the selected mode to `cloud_answer()` in `agent.py` or `local_answer()` in `rag.py`. Both paths reach `retrieve()` in `retrieval.py`. The chat's corpus selects the index, and the sidebar's retrieval strategy applies to PDF searches in either mode.

```mermaid
flowchart TD
    UI["app.py · Streamlit"] --> G["agent.py · Gemini"]
    UI --> Q["rag.py · Local Qwen"]
    G --> T["tools.py · PDF and web search"]
    T --> R["retrieval.py · PDF search"]
    T --> W["Tavily · optional web search"]
    Q --> R
    R --> L["lm_studio.py · embeddings and model switching"]
    Q --> L
    R --> C[("Selected Tax or Labour Chroma index")]
    I["ingest.py"] --> C
    I --> L
    E["evaluate.py"] --> R
```

The Gemini agent chooses tools within a per-request call limit and returns evidence from the tools it ran. Local Qwen retrieves first, unloads the embedder, and then generates from the passages. Both flows share the LM Studio lock with ingestion and evaluation. See [the backend guide](BACKEND_GUIDE.md) for the sequence of calls.

| Directory | Contents |
| --- | --- |
| `data/lhdn_corpus/data/raw/en/` | Reviewed English Public Ruling PDFs |
| `data/labour_corpus/raw/en/` | Reviewed labour-law PDFs |
| `data/chroma_qwen8b/` | Tax 8B Chroma index |
| `data/chroma_labour_qwen8b/` | Labour 8B Chroma index |
| `data/chroma_db/` | Legacy 4B index |
| `data/chat_history.sqlite3` | Conversations, source records and tool traces for the local installation |
| `metadata/` | Reviewed PDFs and hashes in `rulings.csv` and `labour_laws.csv` |
| `evaluation/` | Labelled PDF pages in `golden_questions.json` and `labour_questions.json` |
| `tests/` | Offline retrieval and chat history checks |
| `docs/` | Architecture and backend walkthrough |
| `.streamlit/` | Streamlit server and theme settings |

```powershell
uv run --extra rerank streamlit run app.py
uv run --extra rerank python ingest.py
uv run --extra rerank python evaluate.py
uv run --extra rerank python -m unittest discover -s tests
```

Use the existing 8B index when it is available. Run ingestion when setting up the index or when the reviewed corpus, chunking or embedding configuration changes. See the [README](../README.md) for setup and evaluation options.
