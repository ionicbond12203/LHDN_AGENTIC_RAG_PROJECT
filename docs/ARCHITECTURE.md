# LHDN Agentic RAG — Target Architecture

> **Document purpose:** Architecture-only refactoring specification for a coding agent.
> **Status:** Implemented in the editable `lhdn_rag` package. The UI starts in `app.py`, and CLI runners live in `scripts/`.

## 1. Scope and design principles

Refactor the existing application into a modular, package-based, layered architecture while preserving its observable behavior. The project remains a single Python application with a Streamlit UI, local Chroma storage, Gemini agent orchestration, and a local Qwen answer flow through LM Studio.

- Keep online query processing, offline ingestion, and evaluation independent.
- Maintain one shared retrieval implementation for both answer flows.
- Separate orchestration, tool adapters, retrieval logic, provider integrations, and presentation.
- Centralize configuration and shared data contracts without changing existing defaults or external interfaces.
- Prefer high cohesion, low coupling, explicit dependencies, and simple Python modules over unnecessary abstractions.
- Keep the system a modular monolith; do not introduce microservices, FastAPI, Docker, additional frameworks, or new infrastructure as part of this refactor.

## 2. Target system architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI: app.py]
    UI --> A[Agent / answer-flow entry point]
    A --> G[Gemini agent]
    A --> Q[Local Qwen RAG flow]
    G <--> GP[Gemini provider]
    GP <--> GA[Gemini API]
    G --> P[PDF search tool]
    G --> W[Optional web search tool]
    W <--> T[Tavily API]
    P --> R[Shared retrieval]
    Q --> R
    R --> F[Metadata filtering]
    R --> RR[Optional reranking]
    R <--> C[(ChromaDB)]
    R <--> L[LM Studio provider]
    Q <--> L
    L <--> LS[LM Studio server]
    G --> O[Answer and source data]
    Q --> O
    O --> UI
```

The arrows represent logical collaboration, not an exact call sequence or import graph. The actual ordering of filtering, candidate retrieval and reranking must be preserved from the existing implementation. The Gemini tool loop, tool availability and model-selection conditions must also be preserved. The local Qwen path should not be converted into an agent if it is currently a deterministic RAG flow.

### Offline ingestion

```mermaid
flowchart LR
    PDF[Reviewed PDF corpus] --> V[Validation]
    M[rulings.csv] --> V
    V --> P[PDF page extraction]
    P --> CH[Chunking]
    CH --> E[Embedding through LM Studio provider]
    E --> DB[(ChromaDB index)]
```

Ingestion is a separate execution path, not part of ordinary user requests. Preserve the current file-hash validation, page numbering, chunking, embedding, collection configuration, metadata and indexing behavior.

### Evaluation

```mermaid
flowchart TD
    D[Golden questions and expected PDF pages] --> EV[Evaluation runner]
    EV --> B[Baseline retrieval]
    EV --> R[Retrieval with reranking]
    B --> S[Existing evaluation metrics and output]
    R --> S
```

Both evaluation variants must use the same shared retrieval code as the online system. Evaluation must not become a dependency of the production request path.

## 3. Target folder architecture

```text
LHDN_AGENTIC_RAG_PROJECT/
├── app.py                         # Streamlit entry point, session state, source cards
├── src/
│   └── lhdn_rag/
│       ├── __init__.py
│       ├── config.py              # Centralized configuration; preserve existing defaults
│       ├── schemas.py             # Shared internal data contracts
│       ├── agents/
│       │   ├── __init__.py        # Stable public answer-flow interface, if appropriate
│       │   ├── gemini_agent.py    # Gemini orchestration and tool-call loop
│       │   ├── local_rag.py       # Local Qwen answer flow
│       │   └── prompts.py         # Existing prompts, moved without semantic changes
│       ├── tools/
│       │   ├── pdf_search.py      # PDF search tool definition and adapter
│       │   └── web_search.py      # Optional Tavily tool definition and adapter
│       ├── retrieval/
│       │   ├── retriever.py       # Shared Chroma retrieval pipeline
│       │   ├── filters.py         # Existing ruling/metadata filtering logic
│       │   └── reranker.py        # Existing optional reranking implementation
│       ├── providers/
│       │   ├── gemini.py          # Gemini SDK/client integration
│       │   └── lm_studio.py       # Local embeddings, model loading and switching
│       └── ingestion/
│           ├── pipeline.py        # Ingestion orchestration and index construction
│           ├── validator.py       # Metadata and PDF/hash validation
│           └── pdf_loader.py      # PDF page extraction
├── scripts/
│   ├── ingest.py                  # Thin ingestion execution entry point
│   └── evaluate.py                # Retrieval evaluation entry point and runner
├── evaluation/
│   └── golden_questions.json      # Existing evaluation dataset, unchanged
├── tests/
│   └── unit/
│       └── test_demo.py           # Existing unit tests
├── metadata/
│   └── rulings.csv                # Existing reviewed-document metadata and hashes
├── data/                          # Local runtime data; Git-ignored
│   ├── lhdn_corpus/data/raw/en/    # Existing source PDFs
│   ├── chroma_qwen8b/              # Existing active index
│   └── chroma_db/                  # Existing legacy index; retain without modification
├── docs/
│   ├── ARCHITECTURE.md            # This target architecture, updated to reflect final state
│   └── BACKEND_GUIDE.md           # Existing backend walkthrough
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

Chunking uses the existing LangChain splitter directly in ingestion/pipeline.py. The tests directory contains the existing unit suite.

This is a target responsibility map, not an obligation to create empty or trivial modules. If inspection shows a proposed split would introduce duplication or needless indirection, keep tightly related code together and document the deviation. `src/lhdn_rag/` is the proposed importable package name; use the repository's existing package convention if one already exists. Configure the existing packaging setup so the package is importable without `sys.path` hacks.

The current raw PDF and Chroma directory layout is intentionally retained. Do not relocate, delete, migrate or rebuild existing indexes during an architecture-only refactor. A future move to `data/raw/` and `data/indexes/` should be a separate, explicit migration.

## 4. Module responsibilities and boundaries

| Module | Owns | Must not own |
|---|---|---|
| `app.py` | Streamlit UI, session state, presentation of answers and sources | Retrieval algorithms, tool execution logic, provider internals |
| `agents/gemini_agent.py` | Gemini workflow, tool selection/execution coordination, answer assembly | Chroma queries, PDF ingestion, SDK transport details where separable |
| `agents/local_rag.py` | Existing local Qwen retrieval-and-generation flow | Duplicated retrieval implementation, Streamlit rendering |
| `agents/prompts.py` | Existing prompt templates and instructions | Provider initialization, UI logic |
| `tools/pdf_search.py` | Existing tool schema, input/output adaptation, delegation to retriever | A second retrieval pipeline |
| `tools/web_search.py` | Existing optional Tavily integration and tool adapter | PDF indexing, answer generation |
| `retrieval/retriever.py` | Shared query embedding, Chroma candidate retrieval and pipeline coordination | Agent decisions, UI, ingestion orchestration |
| `retrieval/filters.py` | Existing metadata/ruling filtering logic | LLM calls and UI |
| `retrieval/reranker.py` | Existing optional reranking logic | Agent orchestration, independent index creation |
| `providers/gemini.py` | Existing Gemini client setup and model API interaction | Business-specific orchestration and prompts where separable |
| `providers/lm_studio.py` | Existing local model API, embeddings, model lifecycle and switching | LHDN-specific business logic and UI |
| `ingestion/*` | Document validation, extraction, chunking, embedding/index construction | Interactive question answering |
| `config.py` | Environment variables, model identifiers, paths and existing runtime settings | Business logic, network calls or model loading at import time |
| `schemas.py` | Shared data contracts used across boundaries | Network, filesystem, UI or provider initialization |
| `scripts/*` | Command-line execution and evaluation coordination | Duplicated core algorithms |

Do not create a second Chroma access path for online retrieval. Offline index writing remains the responsibility of ingestion; share any existing low-level index helpers where necessary, without creating cyclic dependencies.

## 5. Dependency architecture

The permitted dependency direction is from higher-level workflows to lower-level capabilities. The graph below shows logical module dependencies, not runtime response flow.

```mermaid
flowchart TD
    UI[app.py] --> A[agents]
    A --> T[tools]
    A --> R[retrieval]
    A --> P[providers]
    T --> R
    R --> P
    R --> C[(ChromaDB)]
    SI[scripts/ingest.py] --> I[ingestion]
    I --> P
    I --> C
    SE[scripts/evaluate.py] --> R
```

All relevant modules may depend on `config.py` and `schemas.py`. These shared modules must not depend on the application, agents, retrieval or providers. Tools may call their required external SDKs, and provider modules must not import agents or Streamlit. Ingestion and evaluation must not import the UI. Avoid circular imports and avoid side-effectful package initialization.

Preserve existing lazy initialization, resource caching and model lifecycle semantics; moving modules must not introduce additional model loads or duplicated API clients.

## 6. Shared configuration and data contracts

Centralize existing configuration in `config.py` as appropriate: model names, endpoint URLs, environment variable names, API keys, file paths, index/collection names, retrieval parameters, chunk parameters, and existing feature flags. Preserve precedence, defaults and optional-feature behavior. Keep secrets in the existing environment/secrets mechanism; never commit credentials.

Use `schemas.py` for genuinely shared internal data contracts if the current implementation would benefit from them. Candidate contracts include a retrieved chunk (text, source identity, page, ruling identifier, existing scores/metadata) and an answer response (answer, sources, existing model information). These are conceptual contracts, not mandatory new field names or types. Derive the actual fields from existing callers, and adapt internally without dropping metadata or altering source cards, citation formatting, score semantics or response shape at existing public boundaries. Do not add new dependencies merely to implement schemas.

## 7. Data and deployment boundaries

| Data / runtime component | Location and ownership |
|---|---|
| Reviewed source PDFs | Existing local corpus under `data/`; unchanged |
| Reviewed ruling metadata | `metadata/rulings.csv`; contents and hashes unchanged |
| Active Chroma index | `data/chroma_qwen8b/`; reuse the existing collection and files |
| Legacy Chroma index | `data/chroma_db/`; retained untouched |
| Golden questions | `evaluation/golden_questions.json`; unchanged |
| Streamlit, Python application, Chroma and LM Studio | Local machine |
| Gemini API and optional Tavily API | External services; preserve current network behavior |

An embedding model is distinct from a generation model. Do not infer the embedding model from an index directory name, change embedding dimensions, alter collection settings or rebuild vectors. Local storage does not imply a fully local workflow: the Gemini path may transmit retrieved text to the cloud. Do not expand the data sent to external services during refactoring.

## 8. Architecture-only refactoring instructions

1. Inspect the actual repository, including imports, function signatures, entry points, configuration, prompts, model lifecycle, tool schemas, retrieval behavior, data paths and tests. Identify discrepancies with this proposal before moving code.
2. Establish the current baseline using the existing tests and, where available, a small existing evaluation run. Record any pre-existing failures or unavailable services. Do not claim a successful baseline if it cannot be run.
3. Introduce the package layout and move existing code according to responsibility. Keep changes mechanical where possible. Centralize configuration and contracts only where they preserve behavior.
4. Update imports, packaging, repository-relative path resolution and documentation. Verify the Streamlit launch and both entry points under `scripts/`. Do not leave two implementations of the same logic.
5. Move `rulings.csv` and `BACKEND_GUIDE.md` only after updating every reference; keep their contents unchanged except necessary path/documentation updates. Keep the existing local data directories intact.
6. Run the existing tests and verify the same evaluation commands against the same corpus, index, configuration and golden questions where dependencies are available. Compare retrieval outputs and metrics under equivalent conditions; generated natural-language responses need not be byte-identical. Update tests mechanically for imports/paths, and add narrowly scoped regression tests only if needed to verify architectural compatibility.
7. Report actual changes, remaining risks, deviations from the target tree, commands executed and verification results. Stop once the architecture refactor is complete.

### Explicitly out of scope

- New agents, tools, retrieval methods, reranking methods, prompts, models or user-facing features.
- Changing chunk size/overlap, embedding model, top-k, filtering rules, tool schemas, model-selection behavior, citations, evaluation metrics or golden data.
- UI redesign, new API endpoints, database migrations, index regeneration, dependency upgrades unrelated to packaging, infrastructure changes or performance tuning.
- Deleting existing local files, credentials, legacy indexes, user changes or compatibility interfaces without explicit approval.
- Fixing unrelated pre-existing bugs as part of the architecture change; report them separately.

## 9. Acceptance criteria

- [ ] The new package layout has explicit responsibilities and no circular dependencies.
- [ ] Gemini and Qwen flows still use one shared retrieval implementation.
- [ ] Existing Streamlit UI, model selection, tool behavior, source cards and configuration are preserved.
- [ ] Ingestion and evaluation run through the entry points under `scripts/`.
- [ ] Both existing Chroma indexes and source PDFs remain intact; no index rebuild is required by the refactor.
- [ ] Metadata, golden questions, prompts and retrieval settings retain their existing semantics.
- [ ] Existing tests pass, or any baseline/environment blockers are clearly documented with evidence.
- [ ] Existing evaluation results are comparable under equivalent conditions; any unverified behavior is explicitly identified.
- [ ] README and backend documentation reflect the actual final layout and commands.
- [ ] No unrelated feature, framework or infrastructure changes are introduced.

**Final deliverable:** a behavior-preserving architecture refactor, not a redesigned RAG system. If the repository contradicts any assumption in this document, prioritize preserving the working system and report the discrepancy rather than inventing missing functionality.
