"""Streamlit chat and direct lookup for the indexed Public Rulings."""

from time import perf_counter

import streamlit as st

from src.agent import MAX_QUESTION_LENGTH, create_runtime, run_agent
from src.config import PRIVATE_INPUT, ServiceError, Settings, load_settings
from src.embeddings import embedding_service_status
from src.evidence import Evidence, official_url
from src.graph import CITATION, AgentResult
from src.retriever import index_settings, read_index_manifest, retrieve_documents

SCOPES = {
    "Active editions": "active",
    "Superseded editions": "superseded",
    "All indexed editions": "all",
}


@st.cache_resource(scope="session", show_spinner=False)
def runtime_for(settings: Settings):
    return create_runtime(settings)


@st.cache_data(ttl=20, scope="session", show_spinner=False)
def model_status(settings: Settings) -> str:
    return embedding_service_status(settings)


def display_sources(sources: list[Evidence], key: str) -> None:
    for number, source in enumerate(sources, 1):
        with st.container(border=True):
            st.text(f"[{number}] {source.title}")
            if source.kind == "local":
                description = (
                    f"{source.pr_id} · {source.lang.upper()} · PDF page {source.page} · "
                    f"Issued {source.issue_date} · {source.status.capitalize()}"
                )
                if source.superseded_by:
                    description += f" by {source.superseded_by}"
                st.text(description)
            elif source.retrieved_at:
                st.text(f"Official web passage · Retrieved {source.retrieved_at}")
            if official_url(source.url):
                st.link_button("Open official source ↗", source.url, key=f"{key}-source-{number}")
            with st.expander("Evidence excerpt"):
                st.text(source.excerpt)
                if source.distance is not None:
                    st.caption(f"Cosine distance {source.distance:.3f} · smaller means closer in the index")


def display_result(result: AgentResult, turn: int) -> None:
    numbers = {source.id: index for index, source in enumerate(result.sources, 1)}
    answer = CITATION.sub(lambda match: f"[{numbers[match[1]]}]", result.answer) if numbers else result.answer
    if result.status == "error":
        st.error(result.error or answer)
    elif result.status == "insufficient":
        st.warning(answer)
    else:
        st.text(answer)
    details = [result.validation] if result.validation else []
    if result.latency_ms is not None:
        details.append(f"{result.latency_ms / 1000:.2f} s")
    if details:
        st.caption(" · ".join(details))
    if result.sources:
        st.markdown("**Cited sources**")
        display_sources(result.sources, f"turn-{turn}")
    if result.tool_calls:
        with st.expander("Executed tools"):
            for call in result.tool_calls:
                st.text(f"{call.name} · {call.status}\n{call.summary}\nCall ID {call.call_id}")
                if call.arguments:
                    st.json(call.arguments)


def render_sidebar(settings: Settings) -> dict | None:
    with st.sidebar:
        st.header("Workspace")
        st.text(f"{settings.chat_provider} model\n{settings.chat_model}")
        st.text(f"{settings.chat_provider} key · {'Configured' if settings.chat_api_key else 'Missing'}")
        st.text(f"Tavily key · {'Configured' if settings.tavily_api_key else 'Missing'}")
        st.text(f"LM Studio · {model_status(settings)}")
        try:
            index = read_index_manifest(settings.chroma_path)
            if index["settings"] != index_settings(settings):
                raise ServiceError("Index settings changed. Rebuild the local index.")
            st.metric("Indexed rulings", len(index["documents"]))
            st.caption(f"{index['chunks']:,} passages")
            with st.expander("Index coverage"):
                for document in index["documents"]:
                    st.text(f"{document['pr_id']} · {document['lang'].upper()} · {document['status']}")
                for warning in index["warnings"]:
                    st.text(warning)
        except ServiceError as error:
            st.warning(str(error))
            index = None
        if st.button("Refresh service status"):
            model_status.clear(settings)
            st.rerun()
    return index


def render_chat(settings: Settings) -> None:
    st.session_state.setdefault("turns", [])
    if st.button("Clear conversation", disabled=not st.session_state.turns):
        st.session_state.turns = []
        st.rerun()
    if not settings.chat_api_key:
        st.info(f"Add {settings.chat_key_name} to .env to enable chat. Search rulings is available with the local index.")
    elif not st.session_state.turns:
        st.caption("Try asking how total income is used to determine chargeable income.")

    for turn, (question, result) in enumerate(st.session_state.turns):
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            display_result(result, turn)

    question = st.chat_input("Ask about Malaysian individual income tax", max_chars=MAX_QUESTION_LENGTH)
    if question:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            with st.spinner("Researching official sources…"):
                history = [
                    (query, result.answer) for query, result in st.session_state.turns
                    if result.status != "error"
                ]
                try:
                    runtime = runtime_for(settings) if settings.chat_api_key else None
                    result = run_agent(question, history, settings=settings, runtime=runtime)
                except ServiceError as error:
                    result = AgentResult(str(error), "error", error=str(error))
            display_result(result, len(st.session_state.turns))
        st.session_state.turns.append((question, result))
        st.rerun()


def render_lookup(settings: Settings, index: dict | None) -> None:
    st.markdown("Search passages from the local Public Rulings index.")
    if index is None:
        st.info("Build the local index with `uv run python -m src.ingestion` to enable search.")
        return
    languages = sorted({document["lang"] for document in index["documents"]}, reverse=True)
    with st.form("lookup_form"):
        query = st.text_input("Keywords", placeholder="Approved donations under subsection 44(6)", max_chars=1000)
        edition, language = st.columns(2)
        scope = edition.selectbox("Edition status", list(SCOPES))
        lang = language.selectbox("Language", languages, format_func={"en": "English", "bm": "Bahasa Malaysia"}.get)
        submitted = st.form_submit_button("Search index", type="primary")
    if submitted:
        start = perf_counter()
        with st.spinner("Searching the local index…"):
            try:
                if PRIVATE_INPUT.search(query):
                    raise ServiceError("Remove the email address or identification number before searching.")
                sources = retrieve_documents(settings, query, language=lang, status=SCOPES[scope])
            except ServiceError as error:
                st.session_state.lookup_result = (query, [], str(error), 0)
            else:
                st.session_state.lookup_result = (query, sources, "", perf_counter() - start)
    if "lookup_result" in st.session_state:
        query, sources, error, elapsed = st.session_state.lookup_result
        if error:
            st.error(error)
        else:
            st.text(f"{len(sources)} passages for “{query}” · {elapsed:.2f} s")
            display_sources(sources, "lookup")


def main() -> None:
    st.set_page_config(page_title="LHDN Tax Intelligence", initial_sidebar_state="expanded")
    st.title("LHDN Tax Intelligence")
    st.markdown("Research Malaysian individual income tax using official Public Rulings.")
    st.caption("Independent research prototype for general information. Use public questions without personal details.")

    try:
        settings = load_settings()
    except ServiceError as error:
        st.error(str(error))
        return
    index = render_sidebar(settings)
    chat, lookup = st.tabs(["Ask the agent", "Search rulings"])
    with chat:
        st.caption(f"Chat uses {settings.chat_provider} and may send public search keywords to Tavily.")
        render_chat(settings)
    with lookup:
        render_lookup(settings, index)


main()
