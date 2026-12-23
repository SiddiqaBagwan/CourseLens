"""Document retrieval module for CourseLens."""

from courselens.retrieval.bm25 import BM25Result, clear_bm25_cache, retrieve_bm25, tokenize
from courselens.retrieval.dense import RetrievalResult, retrieve_dense
from courselens.retrieval.eval import (
    EvalCase,
    MethodMetrics,
    QueryEvalResult,
    compute_hit_at_k,
    compute_mrr_at_k,
    compute_recall_at_k,
    evaluate_retrieval,
    format_comparison_table,
    load_eval_dataset,
)
from courselens.retrieval.rerank import RerankedResult, retrieve_reranked
from courselens.retrieval.rrf import HybridResult, reciprocal_rank_fusion, retrieve_hybrid

__all__ = [
    "BM25Result",
    "EvalCase",
    "HybridResult",
    "MethodMetrics",
    "QueryEvalResult",
    "RerankedResult",
    "RetrievalResult",
    "clear_bm25_cache",
    "compute_hit_at_k",
    "compute_mrr_at_k",
    "compute_recall_at_k",
    "evaluate_retrieval",
    "format_comparison_table",
    "load_eval_dataset",
    "reciprocal_rank_fusion",
    "retrieve_bm25",
    "retrieve_dense",
    "retrieve_hybrid",
    "retrieve_reranked",
    "tokenize",
]
