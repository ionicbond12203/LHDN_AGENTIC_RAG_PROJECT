# Flat modular architecture

Run the demo from the repository root. Each core Python module has one job.

| Module | Responsibility |
| --- | --- |
| `app.py` | Streamlit controls, chat history, answers and source cards |
| `history.py` | Save and reopen local conversations in SQLite |
| `agent.py` | Gemini setup, tool loop, recent conversation context and answer assembly |
| `rag.py` | Retrieve PDF evidence, switch to local Qwen, generate and unload |
| `retrieval.py` | Ruling and page filters, dense search, BM25 with reciprocal rank fusion, optional CPU reranking and PDF source records |
| `tools.py` | Gemini's PDF search tool and official-domain Tavily search |
| `lm_studio.py` | Local model catalog, exclusive model lock, model switching and query embeddings |
| `prompts.py` | Grounding instructions for both answer flows and Gemini's tool instructions |
| `ingest.py` | Validate and chunk the reviewed PDFs, then build the Chroma index |
| `evaluate.py` | Compare retrieval strategies against labelled PDF pages |
| `config.py` | Project-relative paths, shared settings and the `Answer` type |

Start in `app.py` and follow the selected mode to `cloud_answer()` in `agent.py` or `local_answer()` in `rag.py`. Both paths reach `retrieve()` in `retrieval.py`. The sidebar's retrieval selection applies to PDF searches in either mode.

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
    R --> C[("Existing Chroma index")]
    I["ingest.py"] --> C
    I --> L
    E["evaluate.py"] --> R
```

The Gemini agent chooses tools within a per-request call limit and returns evidence from the tools it ran. Local Qwen retrieves first, unloads the embedder, and then generates from the passages. Both flows share the LM Studio lock with ingestion and evaluation. See [the backend guide](BACKEND_GUIDE.md) for the sequence of calls.

| Directory | Contents |
| --- | --- |
| `data/lhdn_corpus/data/raw/en/` | Reviewed English Public Ruling PDFs |
| `data/chroma_qwen8b/` | Active 8B Chroma index |
| `data/chroma_db/` | Legacy 4B index |
| `data/chat_history.sqlite3` | Conversations, source records and tool traces for the local installation |
| `metadata/` | Reviewed editions and hashes in `rulings.csv` |
| `evaluation/` | Labelled PDF pages in `golden_questions.json` |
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
