"""Offline tests for source rank, score boundaries, and dev denominators."""

import pandas as pd
import pytest

from evaluation.retrieval_metrics import evaluate_retrieval, find_source_rank


@pytest.fixture
def evaluation_rows():
    gold = pd.DataFrame([
        ("dev:0", "SUPPORTED", "A"),
        ("dev:1", "REFUTED", "B"),
        ("dev:2", "NEI", "C"),
        ("dev:3", "NEI", "D"),
        ("dev:4", "SUPPORTED", None),
        ("dev:5", "REFUTED", "E"),
    ], columns=["record_id", "verdict", "source_document_id"])
    wrong = [f"wrong{i}" for i in range(10)]
    predictions = pd.DataFrame([
        ("dev:5", []),
        ("dev:1", [*wrong[:2], "B"]),
        ("dev:0", ["A"]),
        ("dev:4", ["A", "B"]),
        ("dev:3", [*wrong, "D"]),
        ("dev:2", [*wrong[:9], "C"]),
    ], columns=["record_id", "retrieved_ids"])
    return gold, predictions


def test_find_source_rank():
    assert find_source_rank("A", ["B", "A"]) == 2
    assert find_source_rank("A", ["B"]) is None
    assert find_source_rank(pd.NA, ["A"]) is None
    assert find_source_rank("A", []) is None


def test_metrics_keep_order_missing_values_and_denominators(evaluation_rows):
    gold, predictions = evaluation_rows
    ranked, summaries = evaluate_retrieval(gold, predictions)
    assert ranked["record_id"].tolist() == gold["record_id"].tolist()
    assert ranked["source_rank"].fillna(-1).tolist() == [1, 3, 10, 11, -1, -1]
    assert ranked["source_available"].tolist() == [True, True, True, True, False, True]
    assert pd.isna(ranked.loc[4, "source_document_id"])
    assert ranked["reciprocal_rank"].tolist() == pytest.approx([1, 1/3, 1/10, 0, 0, 0])
    scopes = {row["scope"]: row for row in summaries}
    assert {scope: row["num_samples"] for scope, row in scopes.items()} == {
        "all_dev": 6, "available_dev": 5, "available_supported_refuted": 3,
        "available_supported": 1, "available_refuted": 2, "available_nei": 2,
    }
    assert [scopes["all_dev"][f"hits@{k}"] for k in (1, 3, 5, 10)] == [1, 2, 2, 3]
    assert scopes["all_dev"]["hit@10"] == 3/6
    assert scopes["available_dev"]["hit@10"] == 3/5
    assert scopes["all_dev"]["mrr@10"] == pytest.approx((1 + 1/3 + 1/10) / 6)
    assert scopes["available_supported_refuted"]["mrr@10"] == pytest.approx((1 + 1/3) / 3)
    for row in summaries:
        hits = [row[f"hit@{k}"] for k in (1, 3, 5, 10)]
        assert 0 <= hits[0] <= row["mrr@10"] <= hits[-1] <= 1
        assert hits == sorted(hits)


def test_no_available_sources_does_not_invent_a_denominator(evaluation_rows):
    gold, predictions = evaluation_rows
    _, summaries = evaluate_retrieval(gold.assign(source_document_id=None), predictions)
    assert summaries[0]["hit@10"] == summaries[0]["mrr@10"] == 0
    assert summaries[1]["num_samples"] == 0
    assert summaries[1]["hit@10"] is summaries[1]["mrr@10"] is None


def test_alignment_rejects_missing_unexpected_and_duplicate_ids(evaluation_rows):
    gold, predictions = evaluation_rows
    with pytest.raises(ValueError, match="Missing prediction IDs"):
        evaluate_retrieval(gold, predictions.iloc[1:])
    with pytest.raises(ValueError, match="unexpected IDs.*outside"):
        evaluate_retrieval(gold, predictions.assign(record_id=lambda frame: frame["record_id"].replace("dev:5", "outside")))
    with pytest.raises(ValueError, match="Duplicate record IDs in predictions"):
        evaluate_retrieval(gold, pd.concat([predictions, predictions.iloc[:1]]))
    with pytest.raises(ValueError, match="Duplicate record IDs in gold"):
        evaluate_retrieval(pd.concat([gold, gold.iloc[:1]]), predictions)
