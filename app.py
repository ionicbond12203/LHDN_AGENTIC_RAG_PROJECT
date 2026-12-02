"""Streamlit UI for the two interview demo paths."""
import os
import re
import sqlite3
import traceback
from html import escape
from importlib import reload
from pathlib import Path
from uuid import uuid4

import httpx
import streamlit as st
from langgraph.errors import GraphRecursionError

from agent import cloud_answer
import history
from lm_studio import catalog, loaded, select_model
from rag import local_answer

# A running Streamlit server can still hold the history module from before chat deletion.
if not hasattr(history, "delete_conversation"):
    reload(history)

st.set_page_config(page_title="Malaysia research demo")

st.session_state.setdefault("conversation_id", None)
try:
    # Import the old transcript if the app was reloaded in a browser session that still has it.
    if previous_turns := st.session_state.get("turns"):
        previous_id = uuid4().hex
        history.save_turns(previous_id, previous_turns)
        st.session_state.conversation_id = previous_id
        del st.session_state["turns"]
    conversation_id = st.session_state.conversation_id
    conversations, turns = history.read_history(conversation_id)
    if conversation_id and not turns:
        st.session_state.conversation_id = None
        st.rerun()
except (OSError, sqlite3.Error):
    st.error("Could not open the local chat history. Check that the data folder is accessible.")
    st.stop()

def dismiss_delete():
    st.session_state.pop("pending_delete", None)


@st.dialog("Delete chat?", on_dismiss=dismiss_delete)
def confirm_delete(chat_id, title):
    st.text(title)
    st.caption("This permanently deletes this conversation and its saved sources.")
    if st.button("Cancel"):
        dismiss_delete()
        st.rerun()
    if st.button("Delete", key=f"delete-{chat_id}", type="primary"):
        try:
            history.delete_conversation(chat_id)
        except (OSError, sqlite3.Error):
            st.error("Could not delete this conversation. Please try again.")
        else:
            dismiss_delete()
            if st.session_state.conversation_id == chat_id:
                st.session_state.conversation_id = None
            st.rerun()


with st.sidebar:
    st.button("New chat", key="new_chat", width="stretch", on_click=st.session_state.update,
              kwargs={"conversation_id": None})
    if conversations:
        st.subheader("Chat history")
        st.html("""
            <style>
            [class*="st-key-history_more_"] button {
                width: 2.25rem;
                position: relative;
            }
            [class*="st-key-history_more_"] button > * { opacity: 0; }
            [class*="st-key-history_more_"] button::after {
                content: "⋯";
                position: absolute;
                inset: 0;
                display: grid;
                place-items: center;
                font-size: 1.35rem;
            }
            @media (hover: hover) and (pointer: fine) {
                [class*="st-key-history_row_"]:not(:hover):not(:focus-within)
                [class*="st-key-history_more_"] { opacity: 0; }
            }
            </style>
        """)
        with st.container(height=240 if len(conversations) > 5 else "content", border=False):
            for saved_id, title in conversations:
                # Streamlit button labels support Markdown. Render questions as plain titles.
                label = re.sub(r"([\\`*_~\[\]])", r"\\\1", title)
                with st.container(key=f"history_row_{saved_id}", horizontal=True,
                                  vertical_alignment="center", gap=None):
                    st.button(label, key=f"chat-{saved_id}", width="stretch",
                              type="secondary" if saved_id == conversation_id else "tertiary",
                              on_click=st.session_state.update, kwargs={"conversation_id": saved_id})
                    with st.container(key=f"history_more_{saved_id}", width=36):
                        with st.popover("More", key=f"more-{saved_id}", type="tertiary",
                                        help="Conversation actions", width="stretch"):
                            if st.button(":red[Delete]", icon=":material/delete_outline:",
                                         key=f"request-delete-{saved_id}", type="tertiary"):
                                st.session_state.pending_delete = (saved_id, title)
    st.divider()
    saved_corpus = turns[0].get("corpus", "tax") if turns else "tax"
    corpus = st.radio("Corpus", ["tax", "labour"], format_func={"tax": "Tax", "labour": "Labour"}.get,
                      index=int(saved_corpus == "labour"), key=f"corpus-{conversation_id or 'new'}",
                      disabled=bool(turns), horizontal=True, help="Start a new chat to change corpus.")
    labour = corpus == "labour"
    reranking = "RAG + Cross-Encoder Reranking"
    hybrid_search = "Hybrid RAG (BM25 + Vector)"
    strategy = st.radio("Retrieval strategy", ["Baseline RAG", reranking, hybrid_search])

if labour:
    st.title("Malaysia labour law demo")
    st.caption("Peninsular Malaysia and Labuan employment law · Federal minimum wages")
else:
    st.title("LHDN research demo")
    st.caption("Educational tax information. Use public questions and check the official sources.")

local = st.session_state.setdefault("use_local_model", False)
with st.container(horizontal=True):
    for use_local, label in [(False, "Gemini"), (True, "Qwen")]:
        st.button(label, key=f"model-{use_local}", type="primary" if local == use_local else "secondary",
                  on_click=st.session_state.update, kwargs={"use_local_model": use_local})

with st.sidebar:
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
    st.markdown("**Example questions**")
    examples = (
        ["What is the ordinary weekly working-hours limit in Penang under Act 265?",
         "Which order extends the Employment Act to Labuan?",
         "What is the minimum monthly wage for an eligible worker in Kuala Lumpur from 1 August 2025?"]
        if labour else
        ["How does PR 5/2022 define aggregate income?",
         "Under PR 4/2024, how are gifts of money to the government treated?",
         "Where does PR 3/2023 discuss the departure levy rebate?"]
    )
    for example in examples:
        st.caption(example)

if pending_delete := st.session_state.get("pending_delete"):
    confirm_delete(*pending_delete)


def connection_failed(error: Exception) -> bool:
    """Gemini's client can wrap the HTTP transport exception."""
    cause = error
    while cause is not None:
        if isinstance(cause, (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError,
                              ConnectionError, TimeoutError)):
            return True
        cause = cause.__cause__ or (None if cause.__suppress_context__ else cause.__context__)
    return False


def show_sources(sources, turn_key):
    # Several retrieved chunks can point to the same PDF page or web page.
    by_url = {}
    for source in sources:
        by_url.setdefault(source["url"], []).append(source)

    with st.expander(f"Retrieved sources ({len(by_url)})"):
        for number, (url, group) in enumerate(by_url.items(), 1):
            source = group[0]
            excerpts = list(dict.fromkeys(item["text"] for item in group if item["text"]))
            key = f"source-{turn_key}-{number}"
            with st.container(border=True, gap="small"):
                st.html(f"<strong>{number}. {escape(source['title'])}</strong>")
                if "pr_id" in source:
                    st.caption(f"{source['pr_id']} · PDF page {source['page']} · {source['status']} · issued {source['issue_date']}")
                elif "law_id" in source:
                    details = [source["citation"], f"PDF page {source['page']}", source["jurisdiction"]]
                    if source["version_as_of"]:
                        details.append(f"as at {source['version_as_of']}")
                    if source["effective_from"]:
                        details.append(f"commencement {source['effective_from']}")
                    st.caption(" · ".join(details))
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.link_button("Open official source", url, key=f"{key}-link")
                    label = "Show excerpt" if len(excerpts) == 1 else f"Show {len(excerpts)} excerpts"
                    show_text = excerpts and st.toggle(label, key=f"{key}-text")
                if show_text:
                    for index, excerpt in enumerate(excerpts):
                        if index:
                            st.divider()
                        st.text(excerpt)


def show_turn(turn, turn_key):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        st.text(turn["answer"])
        st.caption(f"{turn['model']} · {turn['strategy']}")
        if turn["sources"]:
            show_sources(turn["sources"], turn_key)
        # These entries show tools that actually ran for this answer.
        if turn["calls"]:
            with st.expander("Executed tools"):
                for call in turn["calls"]:
                    st.text(f"{call['tool']} · {call['passages']} passages · {call['id']}")


for turn_number, turn in enumerate(turns):
    show_turn(turn, f"{conversation_id}-{turn_number}")

if local:
    st.caption("Local mode answers one standalone question at a time from the indexed PDFs.")
question_placeholder = "Ask about a Malaysian employment law" if labour else "Ask a public question about a Malaysian Public Ruling"
question = st.chat_input(question_placeholder, max_chars=600,
                         key=f"question-{conversation_id or 'new'}")
if question := (question or "").strip():
    message = st.empty()
    try:
        enhanced = strategy == reranking
        hybrid = strategy == hybrid_search
        if local:
            result = local_answer(question, enhanced, progress=message.info, hybrid=hybrid, corpus=corpus)
        else:
            message.info("Gemini is researching your question…")
            try:
                result = cloud_answer(question, enhanced, history=turns,
                                      allow_web=st.session_state.allow_web, hybrid=hybrid, corpus=corpus)
            except Exception as error:
                if not connection_failed(error):
                    raise
                st.info("Gemini is unreachable. Answering with Qwen and the indexed PDFs.")
                result = local_answer(question, enhanced, progress=message.info, hybrid=hybrid, corpus=corpus)
    except GraphRecursionError:
        document = "law" if labour else "Public Ruling"
        st.warning(f"The agent reached its step limit. Try naming one {document} and asking one specific question.")
    except TypeError as error:
        # This signature error usually means the running process still has the older backend loaded.
        if any(f"unexpected keyword argument '{option}'" in str(error) for option in ("allow_web", "corpus")):
            st.error("This Streamlit server is running an older chat backend. Restart the app to load the updated backend.")
        else:
            frame = traceback.extract_tb(error.__traceback__)[-1]
            st.error(f"Chat request failed with TypeError in {Path(frame.filename).name}:{frame.lineno} ({frame.name}).")
    except Exception as error:
        description = str(error).lower()
        if "429" in description or "resource_exhausted" in description or "rate limit" in description:
            st.error("Service rate limit reached. Try later or switch manually to Qwen.")
        elif isinstance(error, RuntimeError) and type(error).__module__ == "builtins":
            st.error(str(error))
        else:
            st.error(f"Request failed ({type(error).__name__}). Check the server, model cache, keys, and index.")
    else:
        saved_id = conversation_id or uuid4().hex
        completed_turn = {**result, "question": question, "strategy": strategy}
        if labour:
            completed_turn["corpus"] = corpus
        try:
            history.save_turns(saved_id, [completed_turn], create=conversation_id is None)
        except (OSError, sqlite3.Error):
            st.error("This answer could not be saved to chat history.")
            show_turn(completed_turn, f"{saved_id}-{len(turns)}")
        else:
            st.session_state.conversation_id = saved_id
            st.rerun()
    finally:
        message.empty()
