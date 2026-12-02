"""Retrieve PDF passages, then switch LM Studio to Qwen to answer locally."""

import httpx
from langchain_openai import ChatOpenAI

from config import BASE, TOKEN, Answer, Corpus
from lm_studio import ensure_model, model_slot, unload_all
from prompts import GROUNDING, LABOUR_GROUNDING, NO_EVIDENCE
from retrieval import passages, pdf_sources, release_reranker, retrieve


def local_answer(question: str, enhanced: bool = False, progress=print, *, hybrid: bool = False,
                 corpus: Corpus = "tax") -> Answer:
    grounding = LABOUR_GROUNDING if corpus == "labour" else GROUNDING
    with model_slot():
        method = "BM25 and Qwen3-Embedding-8B" if hybrid else "Qwen3-Embedding-8B"
        progress(f"Retrieving with {method}…")
        sources = pdf_sources(retrieve(question, enhanced, hybrid=hybrid, corpus=corpus))
        progress("Unloading and verifying the embedding model…")
        # Local retrieval and generation share one model slot. Free it before loading the generator.
        unload_all()
        release_reranker()
        if not sources:
            return {"answer": NO_EVIDENCE, "sources": [], "calls": [], "model": "No generation"}
        # Keep the lock through cleanup so the next request can safely load its own model.
        try:
            progress("Loading local Qwen with a 4096-token context…")
            key, instance = ensure_model("generation")
            model = ChatOpenAI(base_url=BASE + "/v1", api_key=TOKEN, model=instance,
                               reasoning_effort="none", temperature=0, max_tokens=512,
                               timeout=240, max_retries=0, http_client=httpx.Client(trust_env=False))
            progress("Generating from the retrieved passages…")
            # Short excerpts leave room for the question and answer in Qwen's context window.
            response = model.invoke([("system", grounding), ("user", f"Evidence:\n{passages(sources, 650)}\n\nQuestion: {question}")])
            answer = response.text.strip()
            if not answer:
                raise RuntimeError("Local Qwen returned an empty answer. Try a shorter question.")
            return {"answer": answer, "sources": sources, "calls": [], "model": key}
        finally:
            progress("Unloading and verifying the local generator…")
            unload_all()
