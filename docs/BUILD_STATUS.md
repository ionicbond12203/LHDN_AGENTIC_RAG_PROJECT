# Build status

| Phase | Status | Evidence |
|---|---|---|
| Environment | Installed | uv 0.13.5 reused CPython 3.12.12, created `.venv` and installed 132 packages. `uv.lock` exists. |
| Embeddings | Live smoke passed | LM Studio on 127.0.0.1:1234 lists `text-embedding-qwen3-embedding-4b`. `python -m src.embeddings` verified a finite 2,560-dimension query vector and two ordered batch vectors against individual requests. |
| Corpus + retrieval | Live passed | The unchanged upstream downloader fetched six English PDFs. `python -m src.ingestion` indexed 328 physical pages and published 697 chunks. A fresh process retrieved active PR 5/2026 and explicitly filtered historical PR 4/2024. |
| Agent | Live passed | The configured Groq model `qwen/qwen3.8-27b` returned a direct completion and generated calls for all four tools. LangGraph matched the calls and responses by ID. The local and web paths returned recognized citations. |
| Frontend | Live local and web chat passed | Streamlit bound to loopback and returned `ok` from its health endpoint. Two AppTest sessions used the production runtime to render local and web citations, source links and executed tool traces, then cleared the conversation. |
| Verification | Live matrix passed | All ten integration checks passed. The offline suite passed 40 tests. The remaining operational limit is Groq's Free-plan throttle. |

## Offline checks

- `uv run --locked --offline pytest -q` passed 40 tests. The suite uses an HTTP mock, scripted model or fixture vectors where needed. It covers matched tool calls, forged IDs, citations carried over from another turn, current-answer web requirements, bounded searches, retry messages and form-code extraction.
- `uv lock --check --offline` and `python -m compileall -q src evaluation app.py tests` passed.
- PyMuPDFLoader emitted the installed langchain-community sunset warning. The requested loader is retained and its page-mode behavior is covered by tests.

## Live local checks

- `uv run python -m src.embeddings` exercised the loopback model. The final idempotent ingestion run reported 697 chunks and zero new embeddings.
- The indexed English rulings are PR 5/2026, PR 5/2022 and PR 3/2023 (active), and PR 7/2025, PR 4/2024 and PR 6/2023 (superseded). A separate process retrieved active PR 5/2026 and historical PR 4/2024. The upstream clone had no tracked changes after download and indexing.
- `uv run python -m evaluation.evaluate_retrieval` returned page-level Recall@4 of **1.000** and MRR@4 of **0.833** across six manually checked questions. Two questions found the first labelled page at rank two. The sample measures passage retrieval only.
- Live AppTest search for “Approved donations under subsection 44(6)” returned four PR 5/2026 passages in active scope. Superseded scope returned four passages across PR 4/2024, PR 6/2023 and PR 7/2025. Both flows rendered the official source links.

## Live end-to-end checks · 1 December 2026

The run used the configured Groq Free plan and Tavily's included allowance. All questions used public material. The active model was checked via Groq's models endpoint and answered `READY` in a direct ChatGroq call.

| Check | Observed evidence |
|---|---|
| LangGraph execution | Observed the assistant, tools and validation nodes via `stream_mode="updates"`. Inspected the model's tool arguments and matched each executed tool response to the same call ID. |
| Chroma through tool calling | The local active-ruling query supplied `language=en`, `status=active` and `pr_id=PR_2022_05`, and retrieved four passages. The answer to the section 3.1 demo cited the definition on physical PDF page 5. |
| Tavily official search | A standalone search returned three allowlisted HASiL passages. Through the graph, Tavily returned the 2026 filing programme alongside older material. The response cited only the 2026 programme and reported the values in the e-BE row, 30 April 2026 and a 15-day e-Filing grace period. [Official filing programme](https://www.hasil.gov.my/wp-content/uploads/rf-filing-programme-for-2026.pdf) |
| Malaysia time | `get_current_time({})` returned an ISO timestamp with offset `+08:00`. |
| MYR calculator | `calculate_total` received `["1200.50", "350.25"]` and returned `RM 1550.75`. The standalone demo returned the same value. |
| Sequential tools | The live model received the Malaysia timestamp before requesting the calculation in a second assistant round. The final response used both tool values. |
| Version-aware retrieval | The historical call set `status=superseded` and `pr_id=PR_2024_04`. All four matches were from that edition, and the answer cited physical PDF page 6. |
| Citation validation | The accepted local and web IDs matched evidence returned in the same turn. The live request to invent a deduction and cite a made-up ID produced a refusal with zero citations. The forged-ID rejection branch was also checked by a controlled offline test. |
| Streamlit | A loopback server returned `ok` and was stopped after verification. AppTest used the production runtime for both the local PR 5/2022 answer and the Tavily e-BE answer. It checked the rendered links against the backend sources and cleared each conversation. |

Early broad searches hit Groq HTTP 429. The model now targets named ruling IDs, receives compact passages, and has a two-search budget per question. Rate-limit errors surface Groq's numeric retry time when available. Web passage selection keeps the first matching occurrence of a distinctive identifier such as `e-BE`. The documented Groq Free-plan token limit still applies to back-to-back questions. [Groq rate limits](https://console.groq.com/docs/rate-limits)

Reproduce a demo with `uv run python -m src.agent "<question>"` or submit it in a fresh Streamlit conversation. The CLI reports the result, validation, redacted trace and source IDs. The [backend walkthrough](BACKEND_WALKTHROUGH.md#five-live-demo-prompts) lists the tested wording and expected observations.

## Five original prompts with Groq and Gemini · 1 December 2026

Each prompt ran in a fresh conversation through the production LangGraph runtime. Groq used `qwen/qwen3.8-27b`. The repeat used the Google AI Studio configuration and `gemini-3.5-flash-lite`. Both runs used the local index, LM Studio and Tavily when the model requested those tools.

| Original prompt | Groq | Gemini |
|---|---|---|
| What are the allowable deductions for a resident individual under Public Ruling No. 7/2025? | Two unfiltered searches returned later or unrelated active editions. The graph returned insufficient evidence. | The first search set `pr_id=PR_2025_07` and used the default active scope, which returned zero passages. A broader search returned PR 5/2026. The run exhausted its allowed tool calls. |
| Which public ruling supersedes Public Ruling No. 4/2024? | Four matches carried `superseded_by=PR_2025_07`. Groq returned HTTP 429 during generation, including after a retry. | The first search selected PR 4/2024. The second selected PR 7/2025 and retrieved its replacement statement on physical page 66. The draft contained zero valid source IDs and the graph rejected it. [Official replacement statement](https://www.hasil.gov.my/wp-content/uploads/pr-7-2025.pdf#page=66) |
| Search official LHDN websites for the latest individual income tax filing announcements. | Tavily returned three official passages. Groq returned HTTP 429 during generation, including after a retry. | Tavily returned three official passages. The answer cited the YA 2025 e-Filing briefing and passed source-ID validation. It also assigned e-B to non-resident taxpayers carrying on business, contrary to the official filing programme. [Briefing](https://www.hasil.gov.my/wp-content/uploads/T2026_e-filing-made-easy-2026.pdf) · [Official filing programme](https://www.hasil.gov.my/wp-content/uploads/rf-filing-programme-for-2026.pdf#page=1) |
| Retrieve the relevant tax relief limits and use the calculator to calculate their combined amount, assuming full eligibility. | Retrieved four passages and called the time tool. The run returned insufficient evidence before calculation. | Called the time tool and returned a scope message. The prompt leaves the assessment year and relief categories open. |
| What are Malaysia's confirmed individual income tax relief limits for YA 2030? | Groq returned HTTP 429. The retry completed two official searches and hit HTTP 429 before generating an answer. | The run made an official web search and returned insufficient evidence without giving any amounts. This measures the response to the broad question. Some individual provisions already specify periods extending through YA 2030. [Example in PR 7/2025, section 6.22](https://www.hasil.gov.my/wp-content/uploads/pr-7-2025.pdf#page=65) |

With more specific Gemini prompts, section 6.1 of PR 7/2025 returned a cited historical answer from physical PDF page 12. The replacement question returned a cited answer from section 7 on physical page 66. For the calculation, specifying YA 2025 and sections 6.1 and 6.2 produced local retrieval followed by a real `calculate_total` call with `["9000", "8000"]` and the result `RM 17000.00`. The graph classified that turn as a utility response and displayed the calculation and time without the citations in the draft. [PR 7/2025, sections 6.1 and 6.2](https://www.hasil.gov.my/wp-content/uploads/pr-7-2025.pdf#page=12)

The focused e-BE follow-up did not produce an answer. Its first run reported two tool errors. A fresh run made two successful Tavily searches, including a 2026 filing programme, then reached the graph's tool-call limit.

Direct Chroma checks returned four matches for each of PR 7/2025 and PR 4/2024 with `status=superseded` and zero for each with `status=active`. The indexed replacement chain is PR 4/2024 → PR 7/2025 → PR 5/2026. [PR 7/2025](https://www.hasil.gov.my/wp-content/uploads/pr-7-2025.pdf#page=66) · [PR 5/2026](https://www.hasil.gov.my/wp-content/uploads/20261104-PR-5_Taxation-Of-A-Resident-Individualpart-I-Gifts-Or-Contributions-And-Allowable-Deductions.pdf#page=71)

Live Streamlit AppTest confirmed that the page showed Gemini as the selected provider and rendered the cited link to PR 7/2025, physical PDF page 12, with zero app errors or exceptions.

After the Gemini integration, the offline suite passed 42 tests via `.venv\Scripts\python.exe -m pytest -q`. The Gemini transport fixture verified a real calculator execution, replay of a tool-call signature and the SDK's disabled-function-calling mode. The lock file check and Python compilation passed.
