"""Tests for the retrieval evaluation harness and metric calculations."""

import json
from pathlib import Path

import pytest

from courselens.retrieval.eval import (
    EvalCase,
    compute_hit_at_k,
    compute_mrr_at_k,
    compute_recall_at_k,
    evaluate_retrieval,
    format_comparison_table,
    load_eval_dataset,
    main,
)


def test_metric_calculations_hit_recall_and_mrr() -> None:
    relevant = {"c2", "c4"}
    retrieved = ["c1", "c2", "c3", "c4", "c5"]

    assert compute_hit_at_k(retrieved, relevant, k=5) == 1.0
    assert compute_recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)
    assert compute_mrr_at_k(retrieved, relevant, k=5) == pytest.approx(0.5)

    # Cutoff at k=1 misses c2 and c4.
    assert compute_hit_at_k(retrieved, relevant, k=1) == 0.0
    assert compute_recall_at_k(retrieved, relevant, k=1) == 0.0
    assert compute_mrr_at_k(retrieved, relevant, k=1) == 0.0


def test_metric_validation_errors() -> None:
    with pytest.raises(ValueError, match="k"):
        compute_hit_at_k(["c1"], {"c1"}, k=0)
    with pytest.raises(ValueError, match="relevant_ids"):
        compute_recall_at_k(["c1"], set(), k=5)
    with pytest.raises(ValueError, match="relevant_ids"):
        compute_mrr_at_k(["c1"], set(), k=5)


def test_evaluate_retrieval_aggregates_metrics_across_methods() -> None:
    cases: list[EvalCase] = [
        {"query": "q1", "relevant_chunk_ids": ["a", "b"]},
        {"query": "q2", "relevant_chunk_ids": ["c"]},
    ]
    fake_retrievers = {
        "method_a": lambda q: (
            [{"chunk_id": "a"}, {"chunk_id": "x"}]
            if q == "q1"
            else [{"chunk_id": "y"}, {"chunk_id": "c"}]
        ),
        "method_b": lambda q: [{"chunk_id": "z"}],
    }

    report = evaluate_retrieval(cases, k=5, candidate_k=10, retrievers=fake_retrievers)

    assert report["k"] == 5
    assert report["num_queries"] == 2
    assert "completeness" in report["limitation_note"].lower()

    by_method = {row["method"]: row for row in report["summary"]}
    # method_a: q1 -> hit=1, recall=0.5, rr=1.0; q2 -> hit=1, recall=1.0, rr=0.5
    assert by_method["method_a"]["hit_at_k"] == pytest.approx(1.0)
    assert by_method["method_a"]["recall_at_k"] == pytest.approx(0.75)
    assert by_method["method_a"]["mrr_at_k"] == pytest.approx(0.75)

    # method_b: misses both queries
    assert by_method["method_b"]["hit_at_k"] == 0.0
    assert by_method["method_b"]["recall_at_k"] == 0.0
    assert by_method["method_b"]["mrr_at_k"] == 0.0

    table = format_comparison_table(report["summary"], k=5)
    assert "method_a" in table
    assert "Hit@5" in table


def test_load_eval_dataset_and_cli_saves_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset_path = tmp_path / "eval.json"
    output_path = tmp_path / "ignored" / "results.json"
    dataset_path.write_text(
        json.dumps(
            {
                "cases": [
                    {"query": "test query", "relevant_chunk_ids": ["c1"]},
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_eval_dataset(dataset_path)
    assert loaded == [{"query": "test query", "relevant_chunk_ids": ["c1"]}]

    monkeypatch.setattr(
        "courselens.retrieval.eval._default_retrievers",
        lambda *args, **kwargs: {
            "dense": lambda q: [{"chunk_id": "c1"}],
        },
    )

    exit_code = main(
        [
            "--dataset",
            str(dataset_path),
            "--output",
            str(output_path),
            "--k",
            "5",
            "--candidate-k",
            "10",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["summary"][0]["hit_at_k"] == 1.0
    stdout = capsys.readouterr().out
    assert "dense" in stdout
    assert "Hit@5" in stdout
