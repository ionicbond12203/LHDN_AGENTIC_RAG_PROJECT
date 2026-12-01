# Documentation-first engineering and maintainability rules

These are binding requirements, not an optional reading list. The owner has studied LangChain model integration, `create_agent()` and a simple travel agent, and must maintain the generated code after the interview. **Use official public APIs and familiar patterns; build a complete usable application automatically, without approval gates between phases.**

### Research before coding

1. Use the available web/browser/documentation retrieval tool (or an installed official documentation connector if available) to open the relevant official Python documentation pages below before implementing each component. Start from the LangChain overview and its machine-readable documentation index (`https://docs.langchain.com/llms.txt`) to locate moved pages. Follow redirects and check that the page is for the intended Python framework, not JavaScript or Deep Agents. Do not rely on search snippets, memory, random blog examples, or outdated v0.x tutorials.
2. Check the actual installed package versions using `uv tree --depth 1` or `importlib.metadata.version()`. Match documented APIs to installed versions. Use official API reference and package source/release notes for ambiguous signatures, deprecations or breaking changes. Verify import paths, function signatures, small executable examples, and compatibility before integrating. Resolve dependencies with uv and retain `uv.lock`; do not downgrade libraries simply to make legacy snippets work.
3. Build each module from the smallest documented pattern that fits, then add only the project's genuine requirements (LHDN version metadata, source citations, bounded tool calls, external-service errors). Run a component smoke test before wiring it into the app. Proceed automatically to the next component; this is an engineering verification workflow, not a requirement to stop and wait for permission.
4. Create `docs/IMPLEMENTATION_REFERENCES.md` as you work. For each component include official page title and exact URL actually opened, date checked, package/version, public API used, implemented file/function, what was adapted and why, and verification command/result. Mark unreachable documentation or unverified APIs honestly. Do not fabricate browsing, citations, test logs, or claims of compliance. If web access is unavailable, use installed package documentation/signatures and clearly record the limitation; finish other work rather than inventing APIs.
5. If this specification contains an example that conflicts with the installed current public API, use the documented compatible implementation and record the change. Do not silently change the user's requested stack, use a remote embedding service, or remove required evidence checks.

### Official documentation index by module

Use this table as a lookup index; open only pages relevant to the current phase. Do not download the whole documentation site.

| Component | Official documentation to read before implementing | Preferred pattern |
|---|---|---|
| Framework overview | https://docs.langchain.com/oss/python/langchain/overview | Understand high-level agents versus low-level graph orchestration |
| Model | https://docs.langchain.com/oss/python/langchain/models ; https://docs.langchain.com/oss/python/integrations/chat/groq | `ChatGroq`, `.invoke()`, `.bind_tools()` |
| Agent | https://docs.langchain.com/oss/python/langchain/agents | Understand `create_agent()`; use as conceptual baseline, not a duplicate production backend |
| Tools | https://docs.langchain.com/oss/python/langchain/tools | Typed functions with `@tool`, clear descriptions, `.invoke()` |
| Messages | https://docs.langchain.com/oss/python/langchain/messages | `HumanMessage`, `SystemMessage`, `AIMessage`, `ToolMessage`, matching call IDs |
| RAG | https://docs.langchain.com/oss/python/langgraph/agentic-rag | Retriever tool; evidence sufficiency, conditional routing, generation |
| Graph | https://docs.langchain.com/oss/python/langgraph/graph-api ; https://docs.langchain.com/oss/python/langgraph/workflows-agents | `StateGraph`, `MessagesState`, `ToolNode`, conditional edges and graph compilation |
| PDF loader | Find `PyMuPDFLoader` in the official LangChain documentation index/API reference; https://pymupdf.readthedocs.io/en/latest/ | Page-mode loading, metadata, actual text inspection |
| Chunking | https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter | `RecursiveCharacterTextSplitter` |
| Embedding | https://lmstudio.ai/docs/developer/openai-compat/embeddings ; https://reference.langchain.com/python/langchain-openai/embeddings/base/OpenAIEmbeddings ; https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF | Prefer documented `OpenAIEmbeddings` local base URL and raw text input; verify actual server behavior and query formatting |
| Chroma | https://docs.langchain.com/oss/python/integrations/vectorstores/chroma | `Chroma`, persistent directory, metadata filters and similarity search |
| Web | https://docs.langchain.com/oss/python/integrations/tools/tavily_search | `TavilySearch` with official-domain restriction and explicit evidence checks |
| Groq | https://console.groq.com/docs/tool-use/local-tool-calling ; https://console.groq.com/docs/tool-use/overview | Confirm live model availability and tool-calling support |
| Environment | https://docs.astral.sh/uv/guides/projects/ | `uv init`, `uv venv`, `uv add`, `uv run`, `uv sync` |
| UI | https://docs.streamlit.io/ | Native chat widgets, session state and resource caching |

### Readability and architecture acceptance criteria

- Prefer native framework primitives over home-made wrappers. Use plain synchronous Python for this MVP unless an actual requirement justifies async. No needless base classes, factories, dependency-injection containers, generic agent frameworks, multi-agent supervisors, custom event buses, or premature microservices.
- Use one production agent execution path. The explicit LangGraph graph is justified here by the required evidence validation and bounded routing. The high-level `create_agent()` pattern is useful for explaining the tool loop; do not build a second production agent. If a simpler documented mechanism meets every requirement, explain the trade-off before adopting it and retain explicit LangGraph orchestration.
- Use current public APIs. Avoid legacy `LLMChain`, `AgentExecutor`, `initialize_agent`, deprecated LangGraph `create_react_agent`, obsolete `.run()` / `.get_relevant_documents()` patterns, and private/internal attributes as shortcuts. If a compatibility exception is necessary, document and test it. `langchain_community` remains legitimate for documented integrations such as PDF loaders.
- Prefer straightforward named functions with type hints and short docstrings. Use meaningful names such as `load_documents`, `split_documents`, `build_vector_store`, `retrieve_documents`, `call_model`, `route_after_model`, `validate_evidence`, and `run_agent`. Keep modules focused; avoid one giant file and avoid unnecessary one-function modules.
- Follow Python PEP 8 naming and formatting; separate configuration, ingestion, retrieval, tools, graph orchestration, and presentation. Prefer simple control flow; comment non-obvious reasons, not every obvious line. Do not swallow exceptions or print secrets.
- Keep all model IDs, paths, timeouts, index settings and keys in configuration. Preserve one source of truth for each configuration option. No hardcoded user-specific absolute paths.
- Add small executable examples or tests for the real public entry points. Show actual `AIMessage.tool_calls` and matching `ToolMessage.tool_call_id` in redacted debug output. Do not expose hidden reasoning.
- In `docs/BACKEND_WALKTHROUGH.md`, map the code to the official examples and clearly identify project-specific additions. Explain how the owner can add a tool, change embedding model (and rebuild index), change chunking or metadata filters, debug a failed API call, and update dependencies safely.
- Keep an explicit separation between verified runtime results and intended behavior. No invented data, no mock production path, no claims that a citation-ID check proves factual correctness.
