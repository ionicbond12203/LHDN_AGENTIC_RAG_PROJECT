# Architecture and scope

An independent educational research assistant for Malaysian individual income tax Public Rulings (not an official LHDN application or personalised tax adviser).

```mermaid
flowchart TD
  P[Existing LHDN corpus PDFs and metadata] --> I[Offline ingestion and chunking]
  I --> E[LM Studio embedding API]
  E --> C[(Persistent ChromaDB)]
  U[Streamlit user interface] --> A[LangGraph agent]
  A --> G[Groq LLM via ChatGroq]
  G --> A
  A --> T[ToolNode]
  T --> R[Local document search]
  R --> E
  R --> C
  T --> W[Tavily official-source search]
  T --> M[Decimal calculation and MY time]
  T --> A
  A --> V[Evidence and citation checks]
  V --> U
```

### Technology choices

| Component | Implementation |
|---|---|
| Environment | Python 3.12, uv, local .venv |
| LLM | Groq `openai/gpt-oss-20b` (configurable; verify availability and tool calling) |
| Framework | LangChain v1, langchain-groq, LangGraph StateGraph, ToolNode |
| Embedding | LM Studio local HTTP API, Qwen3-Embedding-4B GGUF Q4_K_M |
| Vector storage | langchain-chroma / ChromaDB, persistent local cosine collection |
| Data | Existing LHDN corpus, PyMuPDFLoader, RecursiveCharacterTextSplitter |
| Web search | Tavily, official government source allowlist |
| UI | Streamlit, real backend adapter |
| Testing | pytest, retrieval Recall@K and MRR if manually labelled evidence is available |

Use local embeddings and cloud generation. Retrieved passages may be sent to Groq; do not claim that the system is entirely local or private. No FastAPI, Docker, complex multi-agent design, or cloud deployment required for the interview MVP.

## Suggested minimal repository

```text
lhdn-agentic-rag/
  .venv/
  .env.example
  .env
  .gitignore
  pyproject.toml
  uv.lock
  app.py
  src/
    __init__.py
    config.py
    embeddings.py
    ingestion.py
    retriever.py
    tools.py
    graph.py
    agent.py
  data/
    chroma_db/
  tests/
    test_embeddings.py
    test_tools.py
    test_graph.py
  evaluation/
    golden_questions.json
    evaluate_retrieval.py
  docs/
    BACKEND_WALKTHROUGH.md
    IMPLEMENTATION_REFERENCES.md
  README.md
```

The owner has practised LangChain model integration and a travel agent. Keep code simple and readable: typed functions, useful docstrings, small modules, no excessive abstractions. Notebooks are optional, not a delivery prerequisite.
