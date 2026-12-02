"""Gemini answer flow and its PDF and optional web tool calls."""

import os

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from config import Answer, Corpus
from lm_studio import model_slot
from prompts import (
    GEMINI_INSTRUCTIONS, GROUNDING, LABOUR_GEMINI_INSTRUCTIONS, LABOUR_GROUNDING,
    NO_EVIDENCE, WEB_DISABLED, WEB_ENABLED,
)
from retrieval import named_ruling
from tools import search_labour_documents, search_tax_documents, web_search


def gemini_model():
    if not os.getenv("GEMINI_API_KEY") or not os.getenv("GEMINI_MODEL"):
        raise RuntimeError("Set GEMINI_API_KEY and GEMINI_MODEL in .env, or select Local Qwen.")
    return ChatGoogleGenerativeAI(model=os.environ["GEMINI_MODEL"], api_key=os.environ["GEMINI_API_KEY"],
                                  vertexai=False, max_tokens=1200, timeout=60, max_retries=0)


def cloud_answer(question: str, enhanced: bool = False, history=(), *, allow_web: bool = True,
                 hybrid: bool = False, corpus: Corpus = "tax") -> Answer:
    labour = corpus == "labour"
    tools = [search_labour_documents if labour else search_tax_documents]
    grounding = LABOUR_GROUNDING if labour else GROUNDING
    instructions = LABOUR_GEMINI_INSTRUCTIONS if labour else GEMINI_INSTRUCTIONS
    # The toggle controls which tools Gemini can call. Gemini chooses among them during the run.
    if allow_web:
        tools.append(web_search)
    search_instruction = WEB_ENABLED if allow_web else WEB_DISABLED
    # The middleware caps tool calls. The invocation below also caps the agent's graph steps.
    agent = create_agent(gemini_model(), tools, context_schema=dict,
                         middleware=[ToolCallLimitMiddleware(run_limit=3)],
                         system_prompt=grounding + "\n" + search_instruction + instructions)
    messages = []
    # Keep enough history for follow-ups, including the PDF and physical page the agent may need to reread.
    id_field = "law_id" if labour else "pr_id"
    for turn in history[-2:]:
        pages = dict.fromkeys(f"{s[id_field]} p.{s['page']}" for s in turn.get("sources", []) if id_field in s)
        previous_answer = turn["answer"][:700]
        if pages:
            previous_answer += "\nPreviously retrieved PDF pages: " + ", ".join(pages)
        messages.extend([("user", turn["question"][:500]), ("assistant", previous_answer)])
    messages.append(("user", question))
    # Gemini runs remotely, but its PDF search tool uses the shared LM Studio embedder.
    context = {"enhanced": enhanced, "hybrid": hybrid, "corpus": corpus,
               "edition": None if labour else named_ruling(question)}
    with model_slot():
        state = agent.invoke({"messages": messages}, context=context,
                             config={"recursion_limit": 24, "max_concurrency": 1})
    sources, calls = [], []
    # Tool messages carry the source records that the UI displays alongside the answer.
    for message in state["messages"]:
        if isinstance(message, ToolMessage) and isinstance(message.artifact, list):
            calls.append({"tool": message.name, "id": message.tool_call_id, "passages": len(message.artifact or [])})
            sources.extend(message.artifact or [])
    return {"answer": state["messages"][-1].text.strip() if sources else NO_EVIDENCE,
            "sources": sources, "calls": calls, "model": os.environ["GEMINI_MODEL"]}
