# LHDN Tax Intelligence Agent

Search Malaysian individual income tax Public Rulings and ask evidence-backed questions in Streamlit. **Search rulings** uses the local LM Studio model and Chroma index. **Ask the agent** uses the selected chat provider, Groq or Gemini, to decide when to search the index, search official sites through Tavily, check Malaysia time, or add supplied ringgit amounts.

This is an independent research prototype for general information. Use public questions and omit personal details. The selected chat provider receives your question, up to three previous exchanges and the passages returned to the model. Tavily receives the public keywords used for web searches.

## Start on Windows

From the project root, sync the locked Python 3.12 environment. If you already have a configured `.env`, keep it.

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

In LM Studio, load the existing **Qwen3 Embedding 4B Q4_K_M** model. Start the server on loopback, with LAN access disabled. With the LM Studio CLI available, these commands list models and start the API.

```powershell
lms ls --embedding
lms server start --port 1234 --bind 127.0.0.1
(Invoke-RestMethod 'http://127.0.0.1:1234/v1/models').data | Select-Object id
```

Set `EMBEDDING_MODEL` in `.env` to the exact ID returned for the loaded Qwen3 model. This workspace verified `text-embedding-qwen3-embedding-4b`. Set `LM_STUDIO_API_KEY` if you enabled server authentication. Add `TAVILY_API_KEY` for official web search.

For chat, set `LLM_PROVIDER=groq` and fill `GROQ_API_KEY`, or set `LLM_PROVIDER=gemini` and fill `GEMINI_API_KEY`. The Gemini default is `gemini-3.5-flash-lite`. Keep keys in the local `.env` file. [Google AI Studio API keys](https://aistudio.google.com/apikey)

```powershell
uv run python -m src.embeddings
```

The current workspace already has the six PDFs and a populated local index. On a fresh checkout, use an existing clone with PDFs by pointing `CORPUS_DIR` at it, or use the default workspace location.

```powershell
if (-not (Test-Path data/lhdn_corpus)) {
    git clone https://github.com/ionicbond12203/lhdn_corpus.git data/lhdn_corpus
}
uv run python -m src.corpus
uv run python -m src.ingestion
```

`src.corpus` runs the upstream downloader for missing English PDFs in a staging directory. The upstream manifest and tracked metadata stay intact. To build a different selection, repeat `--pr-id` for the desired rulings and pass `--language en` or `--language bm` for each indexed language. This requires the relevant local PDFs.

```powershell
uv run streamlit run app.py --server.address 127.0.0.1
```

Start in **Search rulings** with “approved donations under subsection 44(6).” Choose an edition status to view active or historical source passages. For a chat example, ask “How does PR 5/2022 describe the computation of chargeable income?” The sidebar shows the actual indexed scope, the configured model, key presence and LM Studio model-list connectivity. [Open the local app](http://127.0.0.1:8501)

## Verify and troubleshoot

```powershell
uv run pytest -q
uv run python -m src.retriever "Approved donations under subsection 44(6)"
uv run python -m src.retriever "Approved donations" --status superseded --pr-id PR_2024_04
uv run python -m evaluation.evaluate_retrieval
uv run python -m src.agent "Calculate the sum of RM 1200.50 and RM 350.25."
```

| Symptom | Check |
|---|---|
| LM Studio is unreachable | Start the server in LM Studio and run `python -m src.embeddings` via uv. Check the model ID and local token. |
| Local index missing or settings changed | Run ingestion after confirming the corpus path, model, chunk size and overlap. |
| Chat key is missing | Fill the key for the selected provider in `.env`. Local search works with LM Studio and the index. |
| Current answer has insufficient evidence | Check the Tavily key, the executed tool trace and the year of assessment in your question. |
| Rate limit or timeout | Review the service error and the configured timeout before retrying. Each request has bounded tool rounds and zero automatic SDK retries. |

The build indexed **697 passages from six English rulings**. The corpus contains three active and three superseded editions. Their status reflects the recorded source snapshot, including the replacement of PR 7/2025 by PR 5/2026. For current questions, chat requires an official web passage. Check the passage’s stated year of assessment and the linked source for context, particularly when PDF text extraction flattens a table.

The latest verification passed **42 offline tests**. Live runs exercised LM Studio embeddings, Chroma retrieval, Groq and Gemini tool calls, Tavily official search and cited Streamlit chat responses. The six-question retrieval check recorded **Recall@4 of 1.000** and **MRR@4 of 0.833**. See the [build status](docs/BUILD_STATUS.md), [implementation references](docs/IMPLEMENTATION_REFERENCES.md) and [backend walkthrough](docs/BACKEND_WALKTHROUGH.md).
