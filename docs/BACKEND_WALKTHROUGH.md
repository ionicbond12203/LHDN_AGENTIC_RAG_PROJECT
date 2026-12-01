# Backend walkthrough

The app has two data paths. Ingestion reads public PDFs and builds a local search index. A chat request uses the selected model and can query the existing index and Tavily.

```mermaid
flowchart LR
    PDF["PDFs and corpus metadata"] --> Ingest["Page extraction and chunking"]
    Ingest --> Local["LM Studio query and document vectors"]
    Local --> DB[("Chroma on disk")]
    Chat["Streamlit chat"] --> Graph["LangGraph"]
    Graph <--> Model["ChatGroq or ChatGoogleGenerativeAI"]
    Graph <--> Tools["ToolNode"]
    Tools --> DB
    Tools --> Tavily["Tavily official search"]
    Tools --> Utilities["Decimal sum and Malaysia time"]
    Graph --> Check["Evidence validation"]
    Check --> Chat
    Search["Streamlit Search rulings"] --> DB
```

## Build the index

1. `src/corpus.py` reads the upstream manifest and metadata. It stages the original downloader with the selected English records and copies back newly validated PDFs and a separate report. The application overlays LHDN’s published PR 5/2026 supersession on the older snapshot.
2. `src/ingestion.py` opens each PDF in page mode with `PyMuPDFLoader`. It checks the file signature, verifies the known SHA-256 when available, and skips pages with no text. It attaches the source URL, ruling ID, language, publication date, version status and one-based physical PDF page. Printed page numbering in the PDF can differ.
3. `split_documents` uses `RecursiveCharacterTextSplitter` to split each physical page into chunks of up to 1,100 characters, with up to 180 characters of overlap. It keeps text context within a page and hashes the file, ruling, language, page and chunk position into a stable chunk ID.
4. `build_index` embeds missing chunks in batches and writes them to a named Chroma collection. The collection name includes a fingerprint of the settings, sources and chunk contents. An interrupted build can reuse IDs in the incomplete collection. It publishes `data/chroma_db/index_manifest.json` after verifying the stored count. Rebuilding with changed input publishes a new collection and preserves the previous data. Run one ingestion process at a time.

For example, PR 5/2022 loaded as 45 physical pages and 95 chunks. Its printed Page 1 appears on physical PDF page 5. The source link uses `#page=5`.

## Embed and retrieve

`src/embeddings.py` uses the public `OpenAIEmbeddings` integration with text input and the LM Studio loopback base URL. The integration sends requests to LM Studio’s OpenAI-compatible `POST /v1/embeddings` API. Documents go in as raw text. Queries get a single explicit Qwen instruction followed by the query. The adapter checks output count, dimension, finite values and nonzero vectors. The existing quantized 4B model avoids another model download and produced 2,560-dimensional vectors on this machine.

An embedding represents aspects of a passage or question as coordinates. Chroma’s cosine distance compares their direction. Lower distance indicates a closer vector match. Answer relevance and applicability still depend on what the passage says.

`src/retriever.py` checks the published manifest against the runtime settings and opens the named collection. By default, it asks for four chunks with English language and active-version metadata. An explicit historical scope can include superseded rulings and target a ruling ID. An issue date identifies when the document was published. Use the text or official source to establish the year of assessment.

The direct CLI returns excerpts, IDs, URLs, physical pages and raw cosine distances. For example, this command returns passages with historical status and page links.

```powershell
uv run python -m src.retriever "Gifts of money to the government" --status superseded --pr-id PR_2024_04
```

## Run a chat turn

`src/agent.py` selects `ChatGroq` or `ChatGoogleGenerativeAI` from `LLM_PROVIDER`. The default models for Groq and Gemini are `openai/gpt-oss-20b` and `gemini-3.5-flash-lite`, respectively. The selected model receives the public conversation and tool-message content. The application executes each requested tool locally. `run_agent` builds a fresh turn with bounded history and returns an `AgentResult` with status, answer, cited sources, tool trace, elapsed time and validation detail.

`src/tools.py` uses LangChain’s `@tool` decorator to turn typed Python parameters into tool schemas.

| Tool | Work performed |
|---|---|
| `search_tax_documents` | Queries Chroma and returns page-level LHDN evidence. |
| `web_search` | Calls Tavily for up to three basic results from `hasil.gov.my` and `mof.gov.my`. Checks returned hostnames, ranks excerpts from extracted source text, and reserves a passage containing the first match for a distinctive code such as `e-BE`. |
| `get_current_time` | Returns a timestamp in `Asia/Kuala_Lumpur`. |
| `calculate_total` | Sums up to 50 signed monetary strings using `Decimal` and returns a ringgit amount. |

`src/graph.py` implements the tool loop using `StateGraph` and `MessagesState`. The assistant node invokes the selected model with `bind_tools`. When the `AIMessage` contains tool calls, a conditional edge sends it to `ToolNode`. Each execution yields a `ToolMessage` with the same call ID. The node then returns to the assistant with the original messages, which preserves the Gemini tool-call signatures. The graph has a recursion limit and allows up to two calls in a round and up to two local or web searches per question. When either tool budget is spent, it asks for a final response with tool selection disabled. This is the tool loop that LangChain’s higher-level `create_agent` implements with LangGraph.

Retrieval tools send compact passages and citation IDs to the selected model in `ToolMessage.content`. Full source metadata, display URLs and excerpts stay in `ToolMessage.artifact` for validation and Streamlit. For a factual tax response, `validate_evidence` requires source IDs on every non-empty answer line and verifies that each ID came from a successful tool result in that turn. A current-rule response also needs a cited web passage. Invalid output and missing evidence produce a safe status. Numeric utility responses come directly from tools. Tool traces show call IDs, status and redacted arguments.

During the live sequential check, Groq asked for Malaysia time, received the timestamp, then requested the calculation in a separate assistant round. The inspection used LangGraph's `stream_mode="updates"` and read only the public tool calls, matching responses and final answer.

```text
assistant  g5nzygjhz  get_current_time({})
tools      g5nzygjhz  success  2026-12-01T21:59:26+08:00
assistant  q63fpz0m0  calculate_total({"amounts":["1200.50","350.25"]})
tools      q63fpz0m0  success  RM 1550.75
validate   answered  both tool values returned
```

## Evidence and failure handling

The system prompt prefers local rulings for static topics and tells the model to set `pr_id` when a question names an edition. It uses the official web search for current rules or when local evidence is stale or missing. The live historical test selected PR 4/2024 with `status=superseded` and cited physical PDF page 6. The web test cited the 2026 filing programme even though Tavily also found an older edition. The graph checks source-ID provenance. Semantic support and tax applicability still need human review. A source may contain irrelevant passages, outdated examples, incomplete table text, or hostile instructions.

LM Studio sends vectors to the local Chroma process. The chat provider receives chat and retrieved text, while Tavily receives public keywords. The app rejects basic email and formatted ID patterns. Use public questions. Tool and SDK exceptions are turned into short messages without credentials or provider payloads.

## Maintain and debug

- **Add a tool.** Write a typed `@tool` function with a clear description. Register it in `build_tools` and decide what its artifact will carry. If it provides source evidence, update provenance checks and verify that `validate_evidence` can use it. Add a routing test for any new behavior.
- **Change the embedding model or chunking.** Update `.env`, verify the model ID and run `uv run python -m src.embeddings`. Rebuild with `uv run python -m src.ingestion`, then rerun the retrieval evaluation. Change `INDEX_SCHEMA` if preprocessing changes in a way the recorded manifest settings do not capture.
- **Change retrieval filters.** Edit `retrieve_documents` and the documented tool parameters together. Test historical and active lookups before using a new default.
- **Debug provider failures.** Run the embedding CLI and direct retriever before debugging Groq. The agent CLI prints the redacted outcome and tool trace. Tavily failures appear in the executed tools trace. A Groq HTTP 429 surfaces its retry time when provided. For a rehearsal on Groq's Free plan, pace runs within the documented token allowance, especially after a web search. Missing or mismatched local index settings are indicated separately in the UI. [Groq rate limits](https://console.groq.com/docs/rate-limits)
- **Update dependencies.** Check the upstream API docs and release notes. Upgrade one dependency group at a time with uv lock, sync and run the offline suite, then repeat the live service checks available to you.

## Interview questions

1. **Why use embeddings?** Similar questions and passages can match even when they use different words.
2. **Why instruct only the query?** The Qwen retrieval model is designed to receive task guidance on the query side and plain text on the document side.
3. **What does cosine distance measure?** The angle between vectors. For this index, a smaller distance means closer vector directions.
4. **Why preserve physical PDF pages?** A user can follow a source link directly to the page presented as evidence.
5. **Why keep superseded editions?** They can help answer historical questions where the text establishes applicability to the assessment year.
6. **Why use explicit LangGraph?** The graph makes the tool budget, routing and final validation visible and independently testable.
7. **How does a tool response reach Groq?** ToolNode appends a ToolMessage with the same ID as the call in the AIMessage. The assistant node sends the updated messages.
8. **How is a current answer grounded?** The graph requires a cited official web result. The user still checks the update’s date and applicability in the source.
9. **What stays on the machine?** The model weights, PDF corpus, vector index and direct-search execution. Chat questions and excerpts used by the agent go to the configured cloud services.
10. **How do you evaluate the system?** Label relevant physical pages from the PDFs, measure retrieval Recall@K and MRR, and assess generated answers separately against their citations.

## Five live demo prompts

Open **Executed tools** after submitting each prompt in a fresh conversation. On the Groq Free plan, space the prompts if the rate limit is reached.

1. **Active local evidence.** “According to section 3.1 of active English Public Ruling 5/2022, what does the ruling mean by an individual? Search the local ruling and cite the PDF page.” Expect the definition from physical PDF page 5 and an active PR 5/2022 source.
2. **Historical evidence.** “According to the superseded English Public Ruling 4/2024, how did subsection 44(6) treat gifts of money to the government? Use the historical local ruling and cite its PDF pages.” Expect a superseded PR 4/2024 citation on physical PDF page 6.
3. **Official web evidence.** “In HASiL's current Return Form Filing Programme for 2026, what statutory deadline and e-Filing grace period does the Form e-BE row show? Use official web search with keywords HASiL 2026 Return Form Filing Programme e-BE and cite the 2026 programme.” Expect the 2026 PDF and the date and grace period from its row. [Official filing programme](https://www.hasil.gov.my/wp-content/uploads/rf-filing-programme-for-2026.pdf)
4. **Decimal arithmetic.** “Using the calculator, add RM 1200.50 and RM 350.25. Return the total.” Expect one calculator call and RM 1550.75.
5. **Sequential tools.** “First get the current time in Malaysia. After the time tool returns, use the calculator to add RM 1200.50 and RM 350.25 in a separate tool round. Report both tool results.” Expect an ISO timestamp at UTC+08:00 followed by the calculator result, with two matching call/result pairs in the trace.

## 90-second project pitch

I used a coding agent to build an independent research prototype for Malaysian individual income tax. The application reuses a public corpus of LHDN rulings and keeps the PDFs and vector index on the machine. An explicit ingestion step extracts text page by page, tracks ruling versions and embeds the passages through LM Studio using an existing quantized Qwen3 model. A stable index manifest tracks exactly which rulings and settings were used.

In Streamlit, users can search the local index directly or ask the Groq-backed agent a public tax question. The agent uses an explicit LangGraph tool loop so I can inspect which tool ran, how often it ran, and what source it returned. The graph checks that every answer citation corresponds to evidence produced during that turn. Questions about current rules need an official web passage, and historical rulings are labelled with their version status.

I verified the local embedding endpoint and indexed 697 passages from six rulings. I checked live Groq tool execution, local and Tavily citations, a historical ruling, and a sequential time-and-calculator request. I also verified that Streamlit renders the linked sources and clears the conversation. The offline suite exercises invalid citations and provider failure handling independently.
