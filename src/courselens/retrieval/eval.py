"""Retrieval evaluation harness comparing dense, BM25, hybrid RRF, and reranked retrieval.

Note on label completeness:
    Metrics computed by this harness (Hit@K, Recall@K, MRR@K) are limited by
    the completeness of the relevance labels in the evaluation dataset.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypedDict

from courselens.ingestion.indexer import DEFAULT_COLLECTION_NAME, DEFAULT_PERSIST_DIR
from courselens.retrieval.bm25 import retrieve_bm25
from courselens.retrieval.dense import retrieve_dense
from courselens.retrieval.rerank import retrieve_reranked
from courselens.retrieval.rrf import retrieve_hybrid

DEFAULT_EVAL_DATASET = Path("eval/retrieval_eval.json")
DEFAULT_EVAL_OUTPUT = Path("data/eval/retrieval_results.json")
LIMITATION_NOTE = (
    "Evaluation metrics are limited by the completeness of the relevance labels "
    "in the dataset (only inspected pages were labeled)."
)


class EvalCase(TypedDict):
    """A single retrieval evaluation query and its relevant chunk IDs."""

    query: str
    relevant_chunk_ids: list[str]


class MethodMetrics(TypedDict):
    """Aggregate evaluation metrics for one retrieval method."""

    method: str
    num_queries: int
    hit_at_k: float
    recall_at_k: float
    mrr_at_k: float


class QueryEvalResult(TypedDict):
    """Per-query evaluation details for one retrieval method."""

    query: str
    relevant_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    hit: float
    recall: float
    reciprocal_rank: float


def compute_hit_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Return 1.0 if at least one relevant ID appears in the top *k* results, else 0.0."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty.")
    top_ids = retrieved_ids[:k]
    return 1.0 if any(cid in relevant_ids for cid in top_ids) else 0.0


def compute_recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Return the fraction of *relevant_ids* found in the top *k* results."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty.")
    top_unique = set(retrieved_ids[:k])
    return len(top_unique & relevant_ids) / len(relevant_ids)


def compute_mrr_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 5,
) -> float:
    """Return reciprocal rank (1/rank) of the first relevant ID in top *k*, else 0.0."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_ids:
        raise ValueError("relevant_ids must not be empty.")
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def load_eval_dataset(dataset_path: str | Path = DEFAULT_EVAL_DATASET) -> list[EvalCase]:
    """Load and validate an evaluation dataset JSON file."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw_cases = raw.get("cases", []) if isinstance(raw, dict) else raw
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError(f"Evaluation dataset contains no cases: {path}")

    cases: list[EvalCase] = []
    for idx, item in enumerate(raw_cases):
        query = str(item.get("query", "")).strip()
        rel_ids = [str(cid) for cid in item.get("relevant_chunk_ids", []) if str(cid).strip()]
        if not query:
            raise ValueError(f"Case {idx} has an empty query.")
        if not rel_ids:
            raise ValueError(f"Case {idx} has no relevant_chunk_ids.")
        cases.append({"query": query, "relevant_chunk_ids": rel_ids})
    return cases


def _default_retrievers(
    persist_directory: str | Path,
    collection_name: str,
    k: int,
    candidate_k: int,
) -> dict[str, Callable[[str], Sequence[dict[str, Any]]]]:
    return {
        "dense": lambda q: retrieve_dense(
            query=q,
            top_k=k,
            persist_directory=persist_directory,
            collection_name=collection_name,
        ),
        "bm25": lambda q: retrieve_bm25(
            query=q,
            top_k=k,
            persist_directory=persist_directory,
            collection_name=collection_name,
        ),
        "hybrid_rrf": lambda q: retrieve_hybrid(
            query=q,
            top_k=k,
            candidate_k=candidate_k,
            persist_directory=persist_directory,
            collection_name=collection_name,
        ),
        "reranked": lambda q: retrieve_reranked(
            query=q,
            top_k=k,
            candidate_k=candidate_k,
            persist_directory=persist_directory,
            collection_name=collection_name,
        ),
    }


def evaluate_retrieval(
    cases: Sequence[EvalCase],
    k: int = 5,
    candidate_k: int = 20,
    persist_directory: str | Path = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    retrievers: dict[str, Callable[[str], Sequence[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Evaluate retrieval methods on *cases* using Hit@k, Recall@k, and MRR@k."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if candidate_k < k:
        raise ValueError("candidate_k must be greater than or equal to k.")
    if not cases:
        raise ValueError("cases must not be empty.")

    active_retrievers = (
        retrievers
        if retrievers is not None
        else _default_retrievers(persist_directory, collection_name, k, candidate_k)
    )

    summary: list[MethodMetrics] = []
    per_method_details: dict[str, list[QueryEvalResult]] = {}

    for method_name, retrieve_fn in active_retrievers.items():
        details: list[QueryEvalResult] = []
        hit_sum = 0.0
        recall_sum = 0.0
        mrr_sum = 0.0

        for case in cases:
            query = case["query"]
            relevant_ids = set(case["relevant_chunk_ids"])
            results = retrieve_fn(query)
            retrieved_ids = [str(r["chunk_id"]) for r in results][:k]

            hit = compute_hit_at_k(retrieved_ids, relevant_ids, k=k)
            recall = compute_recall_at_k(retrieved_ids, relevant_ids, k=k)
            rr = compute_mrr_at_k(retrieved_ids, relevant_ids, k=k)

            hit_sum += hit
            recall_sum += recall
            mrr_sum += rr
            details.append(
                {
                    "query": query,
                    "relevant_chunk_ids": list(case["relevant_chunk_ids"]),
                    "retrieved_chunk_ids": retrieved_ids,
                    "hit": hit,
                    "recall": recall,
                    "reciprocal_rank": rr,
                }
            )

        n = len(cases)
        summary.append(
            {
                "method": method_name,
                "num_queries": n,
                "hit_at_k": hit_sum / n,
                "recall_at_k": recall_sum / n,
                "mrr_at_k": mrr_sum / n,
            }
        )
        per_method_details[method_name] = details

    return {
        "k": k,
        "candidate_k": candidate_k,
        "num_queries": len(cases),
        "limitation_note": LIMITATION_NOTE,
        "summary": summary,
        "details": per_method_details,
    }


def format_comparison_table(summary: Sequence[MethodMetrics], k: int = 5) -> str:
    """Format a compact comparison table of retrieval metrics."""
    header = f"{'Method':<14} | {f'Hit@{k}':>8} | {f'Recall@{k}':>10} | {f'MRR@{k}':>8} | {'Queries':>7}"
    sep = "-" * len(header)
    lines = [header, sep]
    for row in summary:
        lines.append(
            f"{row['method']:<14} | "
            f"{row['hit_at_k']:>8.4f} | "
            f"{row['recall_at_k']:>10.4f} | "
            f"{row['mrr_at_k']:>8.4f} | "
            f"{row['num_queries']:>7d}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running the CourseLens retrieval evaluation harness."""
    parser = argparse.ArgumentParser(
        description="Compare dense, BM25, hybrid RRF, and reranked retrieval."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_EVAL_DATASET,
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_EVAL_OUTPUT,
        help="Path to save machine-readable evaluation JSON.",
    )
    parser.add_argument("--k", type=int, default=5, help="Cutoff rank K (default: 5).")
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20,
        help="Candidate count for hybrid/reranked retrieval (default: 20).",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_PERSIST_DIR,
        help="ChromaDB persistence directory.",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help="ChromaDB collection name.",
    )
    args = parser.parse_args(argv)

    cases = load_eval_dataset(args.dataset)
    report = evaluate_retrieval(
        cases=cases,
        k=args.k,
        candidate_k=args.candidate_k,
        persist_directory=args.persist_dir,
        collection_name=args.collection,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(format_comparison_table(report["summary"], k=args.k))
    print(f"\nNote: {report['limitation_note']}")
    print(f"Saved results to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
