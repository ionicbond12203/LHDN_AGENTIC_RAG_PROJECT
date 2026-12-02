"""Compare page retrieval on all reviewed questions without calling either LLM."""
import argparse
import json
import statistics
from time import perf_counter

import psutil

from lhdn_rag.config import GOLDEN_QUESTIONS
from lhdn_rag.providers.lm_studio import ensure_model, model_slot, unload_all
from lhdn_rag.retrieval.retriever import dense_search
from lhdn_rag.retrieval.reranker import load_reranker, rerank


def metrics(documents, label):
    expected = {(label["pr_id"], page) for page in label["pages"]}
    found = [(doc.metadata["pr_id"], doc.metadata["page"]) for doc in documents]
    # Recall counts distinct labelled pages. Reciprocal rank uses the first matching chunk.
    recall = len(expected.intersection(found)) / len(expected)
    rr = next((1 / rank for rank, page in enumerate(found, 1) if page in expected), 0)
    return recall, rr


def evaluate(baseline_only=False):
    labels = json.loads(GOLDEN_QUESTIONS.read_text(encoding="utf-8"))
    print(f"Dataset: {len(labels)} questions", flush=True)
    with model_slot():
        # Measure the embedder's cold load separately from per-question retrieval.
        unload_all()
        start = perf_counter()
        ensure_model("embedding")
        print(f"Embedding model cold load: {perf_counter() - start:.2f} s", flush=True)
        for enhanced in ([False] if baseline_only else [False, True]):
            if enhanced:
                process = psutil.Process()
                before = process.memory_info().rss
                start = perf_counter()
                load_reranker()
                print(f"Reranker cold initialization: {perf_counter()-start:.2f} s; "
                      f"Python RSS delta {(process.memory_info().rss-before)/2**20:.0f} MiB", flush=True)
            rows, candidate_recalls, rerank_times = [], [], []
            for index, label in enumerate(labels, 1):
                start = perf_counter()
                # Use the same question and edition filters for both strategies.
                candidates = dense_search(label["question"], 10 if enhanced else 4,
                                          label.get("scope_pr_id"), label.get("status", "active"))
                # This timestamp separates candidate retrieval time from the subsequent reranking step.
                after_dense = perf_counter()
                top = rerank(label["question"], candidates) if enhanced else candidates
                elapsed = perf_counter() - start
                recall, rr = metrics(top, label)
                rows.append((recall, rr, elapsed))
                # Candidate recall shows which labelled pages were available before reranking.
                candidate_recalls.append(metrics(candidates, label)[0])
                rerank_times.append(start + elapsed - after_dense)
                print(f"  Q{index}: Recall@4={recall:.2f}, RR@4={rr:.2f}, {elapsed:.2f} s", flush=True)
            averages = [statistics.mean(column) for column in zip(*rows)]
            print(f"{'Enhanced' if enhanced else 'Baseline'}: Recall@4={averages[0]:.3f}, "
                  f"MRR@4={averages[1]:.3f}, mean latency={averages[2]:.2f} s", flush=True)
            if enhanced:
                print(f"Candidate Recall@10={statistics.mean(candidate_recalls):.3f}, "
                      f"mean reranking={statistics.mean(rerank_times):.2f} s, "
                      f"post-scoring RSS delta={(process.memory_info().rss-before)/2**20:.0f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    evaluate(parser.parse_args().baseline_only)


if __name__ == "__main__":
    main()
