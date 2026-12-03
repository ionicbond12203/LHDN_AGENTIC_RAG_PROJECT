# Malaysian Tax and Labour Law Research Demo

[Watch the 3-minute demo on YouTube](https://www.youtube.com/watch?v=tG9TjYVa5nA) to see Gemini search official sources for a seller’s e-Invoice question, then watch local Qwen answer from cited PDF passages with Wi-Fi switched off.

Start a chat in **Tax** for six English-language LHDN income tax Public Rulings, or in **Labour** for private-sector employment law in Peninsular Malaysia and Labuan and the federal Minimum Wages Order. Open the cited PDF pages to check the evidence. Choose Gemini for follow-up questions and optional searches of official websites, or use local Qwen to answer from the indexed PDFs offline.

| Choice | What runs |
|---|---|
| Google Gemini — Agentic RAG | LangChain `create_agent()`, the Gemini Developer API, a local PDF search tool, and official-domain Tavily search. |
| Local Qwen — Two-step RAG | LM Studio embeds the question, Chroma returns passages, and LM Studio switches to Qwen3.5 for one answer. Each question stands alone. |
| Baseline RAG | Dense cosine search returns four PDF chunks. |
| RAG + Cross-Encoder Reranking | Dense search returns ten candidates. A CPU MiniLM CrossEncoder scores them and returns four. |
| Hybrid RAG (BM25 + Vector) | BM25 and dense search each retrieve up to ten PDF chunks. Reciprocal Rank Fusion combines the two rankings and returns four. |

The sidebar's **Retrieval strategy** controls PDF search for both Gemini and Local Qwen.

## Repository layout

The core Python modules live at the repository root. Start with `app.py`, then follow `agent.py` for Gemini or `rag.py` for Local Qwen. Both use `retrieval.py`. Run `ingest.py` to build the index and `evaluate.py` to measure retrieval. See [the architecture](docs/ARCHITECTURE.md) for the module map.

## Run on Windows

1. Use Python 3.12 and uv. Start LM Studio’s server on `127.0.0.1:1234`. Download Qwen3-Embedding-8B Q4_K_M for PDF search and Qwen3.5-9B Q4_K_M for local answers. The application loads and unloads these models as needed.
2. Keep the existing `.env`. On a fresh checkout, copy `.env.example` to `.env` and supply your own `GEMINI_MODEL`, `GEMINI_API_KEY`, and `TAVILY_API_KEY` for cloud mode. For an authenticated local server set `LM_STUDIO_API_KEY`. Local mode needs no cloud credentials.
3. Keep the six downloaded English PDFs in `data/lhdn_corpus/data/raw/en` or point `CORPUS_DIR` at the corpus checkout. The filenames and reviewed edition metadata are in `metadata/rulings.csv`. [Upstream corpus](https://github.com/ionicbond12203/lhdn_corpus)
4. From the project directory, install dependencies, cache the reranker, and launch. Run `ingest.py` if the 8B index still needs to be built.

```powershell
uv sync --locked --extra rerank
uv run --extra rerank hf download cross-encoder/ms-marco-MiniLM-L6-v2 --include "*.json" "*.txt" "model.safetensors"
uv run --extra rerank python ingest.py
uv run --extra rerank streamlit run app.py --server.address 127.0.0.1
```

Baseline and hybrid retrieval can run without `--extra rerank` or the Hugging Face download. The tax index is at `data/chroma_qwen8b`. To replace it, run `uv run python ingest.py --rebuild`. Existing 4B vectors are kept separately.

## Labour corpus

The nine official source PDFs live in `data/labour_corpus/raw/en`, with an independent Chroma index at `data/chroma_labour_qwen8b`. The [labour manifest](metadata/labour_laws.csv) records filenames, official download URLs, territorial scope, version dates and SHA-256 hashes. On a fresh checkout, download each PDF from the manifest and save it under its listed filename. The collection includes the 2011 gazette on the part-time exclusion from termination benefits. For apprenticeship minimum wages, it includes Act A1748, its commencement notice, and the human resources ministry's explanation.

```powershell
uv run python ingest.py --corpus labour
uv run python evaluate.py --corpus labour --skip-reranker
```

After a reviewed change to the labour corpus, rerun ingestion with `--corpus labour --rebuild`. In Streamlit, choose **New chat → Labour**. The corpus is saved with the conversation. The local labour collection covers the Employment Act 1955, the Labuan extension order, federal minimum wages, termination and lay-off benefits, and part-time employment. Sabah and Sarawak's separate labour ordinances are outside the local collection.

## Chat history

Use **New chat** in the sidebar to start a separate conversation. Completed turns, sources and executed tools are saved in `data/chat_history.sqlite3`. Open a conversation under **Chat history** to read it and continue it after a refresh or restart. Browser tabs connected to the same local installation share this history.

Gemini takes up to two previous turns from the selected conversation as context. Local Qwen displays saved turns, and each new question is answered independently.

To delete a conversation, hover over its title or focus it with the keyboard, open the **⋯** menu, and select **Delete**. Check the title in the confirmation dialog before confirming. On touchscreens the menu button stays visible.

## Four questions tested in Streamlit

| Question to paste | Verified path and evidence |
|---|---|
| How does PR 5/2022 define aggregate income? | Local baseline with both cloud keys disabled. The answer referred to physical PDF page 22, one of the four retrieved pages. |
| Under PR 4/2024, how are gifts of money to the government treated? | Gemini with reranking called the local search once and identified the superseded edition, physical page 6. |
| Where does PR 3/2023 discuss the departure levy rebate? | Gemini with baseline retrieved pages 11 and 12. Inspect the source cards alongside the answer. |
| Search the official HASiL website for the 2026 Return Form Filing Programme. What is the title of the programme? | Gemini called Tavily and returned the official programme title with a HASiL PDF link. |

The tested models were `gemini-3.5-flash-lite`, `text-embedding-qwen3-embedding-8b` (4,096 dimensions), and `qwen3.5-9b` (4,096-token context). The index contains 697 chunks from 328 physical pages. The local UI turn took 42.2 s including switching. Catalog polling observed at most one loaded instance, the final generator was unloaded, and available system RAM stayed at or above 6.09 GiB during that run. These timings include model switching and depend on the machine's current load.

## Evaluation

```powershell
uv run --extra rerank python evaluate.py
uv run --extra rerank python -m unittest discover -s tests
```

Use `uv run python evaluate.py --skip-reranker` to compare baseline and hybrid retrieval without MiniLM. Use `--baseline-only` to run only baseline. The evaluation unloads the current LM Studio model to measure a fresh load. All six reviewed questions participate. The scores measure whether labelled PDF pages were retrieved. Answer accuracy requires separate inspection.

| Previous six-question run | Page Recall@4 | MRR@4 | Mean retrieval time |
|---|---:|---:|---:|
| Dense top four | 0.917 | 0.889 | 0.42 s |
| Dense top ten → CPU rerank → four | 0.833 | 0.542 | 0.55 s |

The dense top ten covered all labelled pages (candidate Recall@10 1.000). Reranking recovered the second labelled page for the income computation question, but pushed the departure levy page out of the top four. Baseline is the default. The 8B embedder loaded in 6.18 s. MiniLM took 6.20 s to initialize, added 340 MiB to the Python working set at load and 451 MiB after scoring, and averaged 0.16 s per ten-candidate rerank. These are measurements from this laptop.

In a subsequent run with the 8B embedder already loaded, baseline and hybrid both had page Recall@4 of 0.917. MRR@4 was 0.889 for baseline and 0.833 for hybrid across the same six questions.

## Limits

The local tax index covers six reviewed editions, including superseded rulings. Check the edition status, the applicable assessment year and the original PDF page, especially when a passage includes part of a table. For labour law, check the jurisdiction, effective date and exceptions against the cited provision. Local Qwen uses short excerpts within a 4,096-token context. In cloud mode, Gemini receives the question and retrieved evidence, and Tavily receives search terms when web search runs.

See [the backend guide](docs/BACKEND_GUIDE.md) for the code walkthrough and troubleshooting.
