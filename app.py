"""Streamlit UI for the two interview demo paths."""
import os
import traceback
from html import escape
from pathlib import Path

import streamlit as st
from langgraph.errors import GraphRecursionError

from lhdn_rag.agents import cloud_answer, local_answer
from lhdn_rag.providers.lm_studio import catalog, loaded, select_model

st.set_page_config(page_title="LHDN research demo")
st.title("LHDN research demo")
st.caption("Educational tax information. Use public questions and check the official sources.")

with st.sidebar:
    mode = st.radio("LLM mode", ["Google Gemini — Agentic RAG", "Local Qwen — Two-step RAG"])
    reranking = "RAG + Cross-Encoder Reranking"
    hybrid_search = "Hybrid RAG (BM25 + Vector)"
    strategy = st.radio("Retrieval strategy", ["Baseline RAG", reranking, hybrid_search])
    local = mode.startswith("Local")
    # Only the Gemini path accepts the web-search preference.
    if not local:
        st.session_state.allow_web = st.toggle(
            "🌐 Allow web search", value=st.session_state.get("allow_web", True), key="web_search_toggle",
            help="Allow Gemini to search official websites with Tavily. Turn off to use only indexed PDFs as evidence.",
        )
    try:
        models = catalog()
        active = ", ".join(instance["id"] for _, instance in loaded(models)) or "None"
        target = select_model(models, "generation") if local else os.getenv("GEMINI_MODEL")
        st.caption(f"Answer model: {target} · Loaded in LM Studio: {active}")
    except Exception:
        st.caption("LM Studio status unavailable. Check the loopback server.")
    if st.button("Clear chat"):
        st.session_state.turns = []
        st.rerun()
    st.markdown("**Example questions**")
    for example in ["How does PR 5/2022 define aggregate income?",
                    "Under PR 4/2024, how are gifts of money to the government treated?",
                    "Where does PR 3/2023 discuss the departure levy rebate?"]:
        st.caption(example)

# Streamlit reruns this script after widget interactions. Session state keeps each user's chat.
st.session_state.setdefault("turns", [])


def show_sources(sources, turn_number):
    # Several retrieved chunks can point to the same PDF page or web page.
    by_url = {}
    for source in sources:
        by_url.setdefault(source["url"], []).append(source)

    with st.expander(f"Retrieved sources ({len(by_url)})"):
        for number, (url, group) in enumerate(by_url.items(), 1):
            source = group[0]
            excerpts = list(dict.fromkeys(item["text"] for item in group if item["text"]))
            # Include the turn number so repeated sources in different turns get distinct widget keys.
            key = f"source-{turn_number}-{number}"
            with st.container(border=True, gap="small"):
                st.html(f"<strong>{number}. {escape(source['title'])}</strong>")
                if "pr_id" in source:
                    st.caption(f"{source['pr_id']} · PDF page {source['page']} · {source['status']} · issued {source['issue_date']}")
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.link_button("Open official source", url, key=f"{key}-link")
                    label = "Show excerpt" if len(excerpts) == 1 else f"Show {len(excerpts)} excerpts"
                    show_text = excerpts and st.toggle(label, key=f"{key}-text")
                if show_text:
                    for index, excerpt in enumerate(excerpts):
                        if index:
                            st.divider()
                        st.text(excerpt)


def show_turn(turn, turn_number):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        st.text(turn["answer"])
        st.caption(f"{turn['model']} · {turn['strategy']}")
        if turn["sources"]:
            show_sources(turn["sources"], turn_number)
        # These entries show tools that actually ran for this answer.
        if turn["calls"]:
            with st.expander("Executed tools"):
                for call in turn["calls"]:
                    st.text(f"{call['tool']} · {call['passages']} passages · {call['id']}")


for turn_number, turn in enumerate(st.session_state.turns):
    show_turn(turn, turn_number)

if local:
    st.caption("Local mode answers one standalone question at a time from the indexed PDFs.")
question = st.chat_input("Ask a public question about a Malaysian Public Ruling", max_chars=600)
if question and question.strip():
    message = st.empty()
    try:
        enhanced = strategy == reranking
        hybrid = strategy == hybrid_search
        if local:
            result = local_answer(question.strip(), enhanced, progress=message.info, hybrid=hybrid)
        else:
            message.info("Gemini is researching your question…")
            result = cloud_answer(question.strip(), enhanced, history=st.session_state.turns,
                                  allow_web=st.session_state.allow_web, hybrid=hybrid)
        # Save the completed turn before rerunning so it appears in the history above.
        st.session_state.turns.append({**result, "question": question.strip(), "strategy": strategy})
    except GraphRecursionError:
        st.warning("The agent reached its step limit. Try naming one Public Ruling and asking one specific question.")
    except TypeError as error:
        # This signature error usually means the running process still has the older backend loaded.
        if "cloud_answer() got an unexpected keyword argument 'allow_web'" in str(error):
            st.error("This Streamlit server is running an older chat backend. Restart the app to use the web search toggle.")
        else:
            frame = traceback.extract_tb(error.__traceback__)[-1]
            st.error(f"Chat request failed with TypeError in {Path(frame.filename).name}:{frame.lineno} ({frame.name}).")
    except Exception as error:
        description = str(error).lower()
        if "429" in description or "resource_exhausted" in description or "rate limit" in description:
            st.error("Service rate limit reached. Try later or switch manually to Local Qwen.")
        elif isinstance(error, RuntimeError) and type(error).__module__ == "builtins":
            st.error(str(error))
        else:
            st.error(f"Request failed ({type(error).__name__}). Check the server, model cache, keys, and index.")
    else:
        st.rerun()
    finally:
        message.empty()
