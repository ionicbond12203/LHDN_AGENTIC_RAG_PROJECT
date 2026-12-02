# Follow one question through the code

### 1. Build the library once

In `ingest.py`, `load_chunks()` reads the six tax records in `metadata/rulings.csv` by default. These records preserve the reviewed corpus metadata, including the PR 4/2024 → PR 7/2025 → PR 5/2026 replacement chain. With `--corpus labour`, it reads `metadata/labour_laws.csv` and loads files from `data/labour_corpus/raw/en` into a separate index. Both paths check each local PDF against its reviewed hash, load physical pages with PyMuPDFLoader, and split each page into overlapping chunks of up to 1,100 characters with 180 characters of overlap. Chunks keep the manifest fields and the one-based PDF page. [PyMuPDFLoader](https://reference.langchain.com/python/langchain-community/document_loaders/pdf/PyMuPDFLoader) · [Recursive splitter](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter)

`build_index()` uses LangChain’s OpenAIEmbeddings pointed at LM Studio. It measures the model’s native dimension and writes batches of four raw document chunks to a local cosine Chroma collection. A small `index.json` marks a completed build. An interrupted build can be restarted. `lm_studio.embed_question()` prepends Qwen’s instruction and question labels only to queries. Keep the same model, dimension and instruction during retrieval. Rebuild after changing the corpus, model or chunking. [LM Studio embeddings](https://lmstudio.ai/docs/developer/openai-compat/embeddings) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF) · [LangChain Chroma](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)

### 2. Find passages before generating an answer

In `retrieval.py`, `dense_search()` embeds the question, checks index compatibility and asks Chroma for similar vectors. `ruling_scope()` searches active English editions by default. A named edition such as PR 4/2024 searches that ID across statuses. The cloud tool can also request superseded editions. Which ruling was active at indexing time and which tax year a section applies to are separate facts. Labour retrieval opens its own collection and can narrow a search by law ID and physical page.

`retrieve()` offers three strategies. Baseline returns four dense matches. The reranking mode sends ten dense candidates to `rerank()`. The cross-encoder reads each question and candidate together and keeps the four highest scores. The 512-token input limit can truncate a long pair. The CPU model is cached within the Python process. [CrossEncoder usage](https://www.sbert.net/docs/cross_encoder/usage/usage.html) · [MiniLM model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

Hybrid retrieval runs cosine similarity and BM25 over the same edition and page scope. It calculates BM25 statistics from the scoped chunks already stored in Chroma. Words are case-folded and numeric references such as `4/2024` stay intact. Each search returns up to ten candidates. Reciprocal Rank Fusion adds `1 / (60 + rank)` for each occurrence of a chunk ID, with ranks starting at one, and returns the top four unique chunks. Equal scores use the dense ranking order first. Hybrid works with the existing Chroma index.

### 3. Let Gemini choose a tool

In `agent.py`, `cloud_answer()` passes a ChatGoogleGenerativeAI model, two decorated functions, and a grounding prompt to `create_agent()`. LangChain runs its tool loop on LangGraph. A tool-call middleware limits each request to three executions and a recursion limit bounds graph steps. The latest two displayed turns supply brief conversation context. [Agents](https://docs.langchain.com/oss/python/langchain/agents) · [Tool-call limits](https://docs.langchain.com/oss/python/langchain/middleware/built-in) · [Gemini integration](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai) · [Google function calling](https://ai.google.dev/gemini-api/docs/function-calling)

In `tools.py`, `@tool` exposes typed arguments and the docstring to the model. Gemini receives either `search_tax_documents()` or `search_labour_documents()` based on the chat's corpus. The tools receive the sidebar strategy through `ToolRuntime.context`. `web_search()` calls Tavily’s search endpoint with a timeout and checks returned HTTPS hostnames against the selected corpus's official sites. Each tool returns a short passage string for Gemini and the full source records as a tool artifact. [Tools](https://docs.langchain.com/oss/python/langchain/tools) · [Tavily search](https://docs.tavily.com/documentation/api-reference/endpoint/search)

An `AIMessage` can request a tool. Its `ToolMessage` contains the execution result and matching call ID. `cloud_answer()` reads the current invocation’s tool artifacts to construct source cards and traces. `app.py` displays those links separately from the model’s plain-text answer. A source card means a passage was retrieved. It does not certify every generated claim. [Messages](https://docs.langchain.com/oss/python/langchain/messages)

### 4. Run the local backup safely

`local_answer()` in `rag.py` takes the shared file lock, retrieves and optionally reranks, keeps the ordinary Python source records, unloads the embedder, clears the reranker cache, and loads the generator. It sends bounded snippets and the current question to ChatOpenAI on localhost. The tested 9B model uses `reasoning_effort="none"` so its short output allowance goes to the visible answer. A `finally` block unloads the generator. The lock covers UI sessions, ingestion and evaluation. Keep other LM Studio clients idle during a demo.

`lm_studio.ensure_model()` discovers downloaded model keys with GET /api/v1/models. `unload_all()` posts **loaded instance IDs** to /unload and polls until none remain. Only then can /load receive a **downloaded model key**. The function verifies the returned instance before passing its ID to the OpenAI-compatible inference client. If a switch fails, inspect LM Studio’s loaded models, unload them manually, confirm an empty list, then retry. [LM Studio native API](https://lmstudio.ai/docs/developer/rest) · [Load](https://lmstudio.ai/docs/developer/rest/load) · [Unload](https://lmstudio.ai/docs/developer/rest/unload) · [ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)

### 5. Measure and debug

`evaluate.py` uses identical labels and scope filters across strategies. `metrics()` computes page Recall@4 as the fraction of distinct labelled pages present in four chunks. Reciprocal rank is 1 divided by the rank of the first relevant chunk, or zero on a miss. MRR@4 is its mean across questions. The stopwatch includes query embedding and search, plus fusion or reranking when selected. Model cold starts are printed separately. RSS is the Python process working set and includes runtime libraries.

- **Wrong edition:** Inspect the returned PR ID and status. Include the edition number in the question.
- **Missing index or dimension mismatch:** Run `uv run python ingest.py --rebuild` using the intended 8B model. The legacy 4B index has a different location.
- **Reranker unavailable:** Cache the model with the README command, restart the app and retry, or select baseline.
- **Gemini rate limit:** Select Local Qwen in the sidebar. Change `GEMINI_MODEL` in `.env` to another tool-capable Gemini Developer API model and restart when needed.
- **Local generator too slow:** Set `LOCAL_QWEN_MODEL` to the exact downloaded Qwen3.5-4B key shown by LM Studio, then restart. Reducing embedding output dimension changes the vector index and leaves model weight memory largely unchanged.
- **Add a tool:** Write a typed `@tool` function in `tools.py`, add it to `create_agent()` in `cloud_answer()`, and give it a short description. Evidence-producing tools should return the same passage string and source-list pair.
