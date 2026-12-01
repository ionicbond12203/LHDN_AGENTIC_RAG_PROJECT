"""Measure page-level retrieval against manually checked local PDF passages."""

import json
from pathlib import Path
from statistics import mean

from src.config import ServiceError, load_settings
from src.retriever import read_index_manifest, retrieve_documents


def main() -> None:
    settings = load_settings()
    cases = json.loads(Path(__file__).with_name("golden_questions.json").read_text(encoding="utf-8"))
    index = read_index_manifest(settings.chroma_path)
    covered = {row["pr_id"] for row in index["documents"] if row["lang"] == "en"}
    missing = {case["pr_id"] for case in cases} - covered
    if missing:
        raise ServiceError(f"Index is missing evaluation rulings: {', '.join(sorted(missing))}.")
    recalls, reciprocal_ranks = [], []
    for number, case in enumerate(cases, 1):
        expected = {(case["pr_id"], page) for page in case["pages"]}
        results = retrieve_documents(
            settings, case["question"], status=case.get("status", "active"), pr_id=case.get("scope_pr_id"),
        )
        retrieved = [(source.pr_id, source.page) for source in results]
        recall = len(expected.intersection(retrieved)) / len(expected)
        first_rank = next((rank for rank, page in enumerate(retrieved, 1) if page in expected), None)
        reciprocal_rank = 1 / first_rank if first_rank else 0
        recalls.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        print(f"{number}. Recall {recall:.3f}, RR {reciprocal_rank:.3f} · {retrieved}")
    print(f"{len(cases)} queries · Recall@{settings.top_k} {mean(recalls):.3f} · MRR@{settings.top_k} {mean(reciprocal_ranks):.3f}")


if __name__ == "__main__":
    try:
        main()
    except ServiceError as error:
        raise SystemExit(str(error)) from None
