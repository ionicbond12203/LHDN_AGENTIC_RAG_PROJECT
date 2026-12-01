---
name: lhdn-build
description: Build, test, debug, or maintain the LHDN Tax Intelligence Agent. Use for uv setup, corpus ingestion, LM Studio embeddings, ChromaDB RAG, Groq tool calling, Tavily web search, LangGraph orchestration, Streamlit integration, and interview-ready documentation.
compatibility: Requires a coding agent with filesystem and shell access. Live tests need internet, Groq and Tavily credentials, local LM Studio, and public LHDN PDFs.
---

# LHDN build workflow

Deliver a working application, not another plan. Follow root `AGENTS.md` throughout. The project is greenfield except for the existing corpus repository and locally downloaded embedding models. The owner wants understandable code, not a requirement to type it personally.

## Load instructions progressively

At start read [engineering rules](references/engineering-rules.md), then the [project architecture](references/architecture.md), and inspect `docs/BUILD_STATUS.md` if present. For each phase read only the listed reference and relevant code/tests. Use official online references in that phase; do not prefetch all documentation or read all phase files upfront. If this is maintenance rather than a fresh build, read only the affected phase plus engineering rules and relevant verification criteria.

| Phase | Read when needed | Exit evidence |
|---|---|---|
| 1 Environment | [setup](references/setup.md) | uv project, Python 3.12, `.venv`, dependencies import, safe config |
| 2 Embeddings | [embeddings](references/embeddings.md) | actual LM Studio model ID, vector/batch smoke test or precise blocker |
| 3 Corpus + retrieval | [rag](references/rag.md) | valid local PDFs, persisted ChromaDB, real top-k evidence and metadata |
| 4 Agent | [agent](references/agent.md) | Groq model + four tools, explicit graph, bounded calls and evidence validation |
| 5 Frontend | [frontend](references/frontend.md) | real `run_agent` contract, UI displays actual results and errors |
| 6 Verification | [verification](references/verification.md) | offline and live test report, launch commands, maintainability docs |

## Execution loop (automatic)

1. Read phase reference and the corresponding official pages; verify package versions/API signatures. Use small executable smoke tests.
2. Implement only what the current phase requires, using existing project components. No gratuitous abstractions, new services or duplicated agent runtimes.
3. Run checks, fix bugs, record actual outcomes in `docs/BUILD_STATUS.md` and sources in `docs/IMPLEMENTATION_REFERENCES.md`.
4. Continue automatically to the next phase. If an external dependency fails, record the blocker and finish independent tasks. Never claim a blocked live check passed.
5. Before delivery, reread verification criteria and run final integration checks. Document actual files, how to launch, test, debug and extend them.

## Context recovery

If context is compacted or a new session starts, read root instructions, this skill, current status and only the relevant reference. Check actual files and rerun critical checks as needed. Do not restart completed work or assume old test logs prove the current build works.

Use [status template](assets/BUILD_STATUS_TEMPLATE.md) if the progress file does not exist. The template is not evidence of completed work.
