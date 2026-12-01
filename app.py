"""Streamlit UI for the two interview demo paths."""
import os

import streamlit as st
from langgraph.errors import GraphRecursionError

from agent import cloud_answer, local_answer
from lm_studio import catalog, loaded, select_model

st.set_page_config(page_title="LHDN research demo")
st.title("LHDN research demo")
st.caption("Educational tax information. Use public questions and check the official sources.")

with st.sidebar:
    mode = st.radio("LLM mode", ["Google Gemini — Agentic RAG", "Local Qwen — Two-step RAG"])
    strategy = st.radio("Retrieval strategy", ["Baseline RAG", "RAG + Cross-Encoder Reranking"])
    local = mode.startswith("Local")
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

st.session_state.setdefault("turns", [])


def show_turn(turn, turn_number):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        st.text(turn["answer"])
        st.caption(f"{turn['model']} · {turn['strategy']}")
        if turn["sources"]:
            with st.expander("Retrieved sources"):
                for number, source in enumerate(turn["sources"]):
                    st.write(source["title"])
                    if "pr_id" in source:
                        st.caption(f"{source['pr_id']} · PDF page {source['page']} · {source['status']} · issued {source['issue_date']}")
                    st.link_button("Open official source", source["url"], key=f"source-{turn_number}-{number}")
                    st.text(source["text"])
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
        enhanced = strategy.startswith("RAG +")
        if local:
            result = local_answer(question.strip(), enhanced, progress=message.info)
        else:
            message.info("Gemini is researching your question…")
            result = cloud_answer(question.strip(), enhanced, history=st.session_state.turns)
        st.session_state.turns.append({**result, "question": question.strip(), "strategy": strategy})
    except GraphRecursionError:
        st.warning("The agent reached its step limit. Try naming one Public Ruling and asking one specific question.")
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
