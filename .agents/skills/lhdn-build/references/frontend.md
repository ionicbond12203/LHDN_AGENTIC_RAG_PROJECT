# Frontend reference

Read the relevant Streamlit official chat, session state and caching docs: https://docs.streamlit.io/ .

## Frontend and integration contract

Build a professional but simple Streamlit chat UI. `app.py` calls real `src.agent.run_agent`, not a mock backend. No ingestion or graph logic in the UI. Cache expensive client/resource initialization where safe; avoid sharing mutable conversation state. Use `st.session_state` for per-user chat display, `st.chat_input`, `st.chat_message`, a sidebar, clear-chat action, spinner, actual index scope and health checks. Show model, LM Studio connectivity, indexed document count, actual sources, actual tool trace, and measured latency. Display actionable errors for missing credentials, local model/server, empty collection, timeout and rate limit. If backend is unavailable, show error, never a fabricated response. Include independent-prototype disclaimer.

Stable contract (optional bounded history can be added as a keyword parameter):

```python
def run_agent(question: str, *, history=None) -> dict:
    # returns actual values, never placeholders in production
    ...
```

```json
{
  "answer": "",
  "sources": [],
  "tool_calls": [],
  "latency_ms": null,
  "status": "error",
  "error": "Backend unavailable"
}
```

For each actual source return `id`, `kind` (pdf/web), `title`, `url`, `page` (null for web), `pr_id`, `issue_date`, `version_status`, and `excerpt`. Tool trace entries include `id`, `name`, `arguments`, `status`, and bounded `result_summary`. Measure latency with `time.perf_counter()`. Validate URLs before linking. Do not render arbitrary HTML from retrieved sources.
