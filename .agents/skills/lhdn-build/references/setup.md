# Setup reference

Official docs: https://docs.astral.sh/uv/guides/projects/ . Check actual uv and Python installation.

## Setup on Windows

If starting outside the project folder:

```powershell
uv --version
uv init lhdn-agentic-rag --python 3.12
cd lhdn-agentic-rag
uv venv --python 3.12
# Optional activation; uv run also works without activation:
.\.venv\Scripts\Activate.ps1
uv add langchain langgraph langchain-groq langchain-chroma langchain-openai
uv add langchain-community langchain-text-splitters pymupdf
uv add langchain-tavily requests pypdf python-dotenv tzdata streamlit
uv add --dev pytest ipykernel
uv run python --version
uv tree --depth 1
```

If already in an existing workspace, initialise in place only if needed (`uv init --python 3.12`); do not create an unnecessary nested project. Use VS Code interpreter `.venv\Scripts\python.exe`. Do not weaken system execution policy just to activate the venv; use `uv run` instead.

Create `.env.example` with placeholders and create `.env` only if missing. Never overwrite populated `.env`.

```dotenv
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-20b
TAVILY_API_KEY=
LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1
LM_STUDIO_API_KEY=lm-studio
# Exact ID returned by /v1/models; must be set to the loaded 4B embedding model.
EMBEDDING_MODEL=
CORPUS_DIR=../lhdn_corpus
CHROMA_PATH=./data/chroma_db
TOP_K=4
EMBED_BATCH_SIZE=8
MAX_TOOL_ROUNDS=4
```

Exclude `.env`, `.venv/`, caches, local PDFs, `data/chroma_db/` and other generated index artifacts from Git. Keep `.env.example`, `pyproject.toml`, `uv.lock`, code and documentation versioned.
