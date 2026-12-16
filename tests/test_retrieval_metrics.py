"""Offline tests for source rank, score boundaries, and dev denominators."""

import pandas as pd
import pytest

from evaluation.retrieval_metrics import (
    evaluate_retrieval,
    evaluate_retrieval_observations,
    find_source_rank,
)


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


def test_configurable_scopes_distinguish_short_empty_and_missing_retrieval():
    gold = pd.DataFrame([
        ("A", "SUPPORTED", "S1"),
        ("B", "REFUTED", "S2"),
        ("C", "NEI", "S3"),
        ("D", "REFUTED", "S4"),
        ("E", "SUPPORTED", None),
        ("F", "NEI", "S6"),
    ], columns=["record_id", "verdict", "source_document_id"])
    observed = pd.DataFrame([
        ("E", ["X"]), ("D", []), ("C", ["X", "Y", "Z", "W", "S3"]),
        ("B", ["X", "Y", "S2"]), ("A", ["S1"]),
    ], columns=["record_id", "retrieved_ids"])

    ranked, summaries = evaluate_retrieval_observations(gold, observed, retrieval_depth=10, cutoffs=(1, 3, 5))

    assert ranked["record_id"].tolist() == list("ABCDEF")
    assert ranked["source_rank"].tolist() == [1, 3, 5, pd.NA, pd.NA, pd.NA]
    assert ranked["source_available"].tolist() == [True, True, True, True, False, True]
    assert ranked["source_hit"].tolist() == [True, True, True, False, False, pd.NA]
    assert ranked["retrieval_observed"].tolist() == [True, True, True, True, True, False]
    assert ranked.loc[2, "retrieved_ids"] == ["X", "Y", "Z", "W", "S3"]
    assert ranked["retrieved_count"].tolist() == [1, 3, 5, 0, 1, pd.NA]
    assert pd.isna(ranked.loc[5, "reciprocal_rank"])
    scopes = {row["scope"]: row for row in summaries}
    assert scopes["all_dev"] == {
        "scope": "all_dev", "planned": 6, "num_samples": 5, "retrieval_unobserved": 1,
        "mean_retrieved_documents": 2.0,
        "hits@1": 1, "hit@1": 1/5, "mrr@1": 1/5,
        "hits@3": 2, "hit@3": 2/5, "mrr@3": (1+1/3)/5,
        "hits@5": 3, "hit@5": 3/5, "mrr@5": (1+1/3+1/5)/5,
    }
    assert scopes["available_dev"]["num_samples"] == 4
    assert scopes["available_dev"]["hit@5"] == 3/4
    assert scopes["available_nei"]["planned"] == 2
    assert scopes["available_nei"]["num_samples"] == 1
    assert scopes["available_nei"]["mrr@5"] == 1/5


def test_observed_hit_spans_recorded_depth_independently_of_reported_cutoffs(evaluation_rows):
    gold, observed = evaluation_rows
    ranked, _ = evaluate_retrieval_observations(gold, observed, retrieval_depth=11, cutoffs=(3, 1))
    assert ranked.loc[3, "source_rank"] == 11
    assert ranked.loc[3, "source_hit"]
    assert ranked.loc[3, "reciprocal_rank"] == 0


@pytest.mark.parametrize("cutoffs", [(), (True,), (0,), (-1,), (1.0,), ("1",), b"1", (3, 3)])
def test_rejects_invalid_cutoffs(evaluation_rows, cutoffs):
    gold, observed = evaluation_rows
    with pytest.raises(ValueError, match="[Cc]utoffs"):
        evaluate_retrieval_observations(gold, observed, retrieval_depth=11, cutoffs=cutoffs)


@pytest.mark.parametrize("depth", [True, 0, -1, 5.0, None])
def test_rejects_invalid_retrieval_depth(evaluation_rows, depth):
    with pytest.raises(ValueError, match="retrieval_depth"):
        evaluate_retrieval_observations(*evaluation_rows, retrieval_depth=depth, cutoffs=(1,))


def test_rejects_cutoffs_and_result_lengths_above_recorded_depth(evaluation_rows):
    with pytest.raises(ValueError, match="cutoff exceeds"):
        evaluate_retrieval_observations(*evaluation_rows, retrieval_depth=5, cutoffs=(10,))
    with pytest.raises(ValueError, match="Returned documents exceed"):
        evaluate_retrieval_observations(*evaluation_rows, retrieval_depth=5, cutoffs=(5,))


@pytest.mark.parametrize(("ids", "error", "message"), [
    (["A", "A"], ValueError, "Duplicate document IDs"),
    (["A", ""], ValueError, "Invalid document IDs"),
    ([1], ValueError, "Invalid document IDs"),
    ([["A"]], ValueError, "Invalid document IDs"),
    ("A", TypeError, "ordered sequence"),
    ({"A"}, TypeError, "ordered sequence"),
    (None, TypeError, "ordered sequence"),
])
def test_rejects_bad_retrieved_ids(evaluation_rows, ids, error, message):
    gold, observed = evaluation_rows
    observed = observed.iloc[:1].assign(retrieved_ids=[ids])
    with pytest.raises(error, match=message):
        evaluate_retrieval_observations(gold, observed, retrieval_depth=5, cutoffs=(1,))


@pytest.mark.parametrize(("record_id", "message"), [(None, "Invalid record IDs"), ("outside", "Unexpected")])
def test_rejects_invalid_or_unexpected_observation_ids(evaluation_rows, record_id, message):
    gold, observed = evaluation_rows
    with pytest.raises(ValueError, match=message):
        evaluate_retrieval_observations(
            gold, observed.iloc[:1].assign(record_id=record_id), retrieval_depth=5, cutoffs=(1,),
        )


def test_rejects_invalid_gold_label_and_source_id(evaluation_rows):
    gold, _ = evaluation_rows
    with pytest.raises(ValueError, match="Invalid gold labels"):
        evaluate_retrieval_observations(gold.assign(verdict="unknown"), pd.DataFrame(), retrieval_depth=5, cutoffs=(1,))
    with pytest.raises(ValueError, match="Invalid source document IDs"):
        evaluate_retrieval_observations(
            gold.assign(source_document_id=" "), pd.DataFrame(), retrieval_depth=5, cutoffs=(1,),
        )


@pytest.mark.parametrize("has_gold", [True, False])
def test_undefined_scores_in_empty_observation_scopes(evaluation_rows, has_gold):
    gold, _ = evaluation_rows
    ranked, scopes = evaluate_retrieval_observations(
        gold if has_gold else pd.DataFrame(), pd.DataFrame(), retrieval_depth=5, cutoffs=(1, 5),
    )
    assert len(ranked) == (6 if has_gold else 0)
    assert not ranked["retrieval_observed"].any()
    for scope in scopes:
        assert scope["planned"] == scope["retrieval_unobserved"]
        assert scope["num_samples"] == scope["hits@1"] == scope["hits@5"] == 0
        assert scope["hit@1"] is scope["mrr@5"] is scope["mean_retrieved_documents"] is None


def test_legacy_evaluator_keeps_record_and_summary_schema(evaluation_rows):
    ranked, summaries = evaluate_retrieval(*evaluation_rows)
    assert list(ranked.columns) == [
        "record_id", "verdict", "source_document_id", "retrieved_ids",
        "source_rank", "source_available", "reciprocal_rank",
    ]
    assert list(summaries[0]) == [
        "scope", "num_samples", "hits@1", "hit@1", "hits@3", "hit@3",
        "hits@5", "hit@5", "hits@10", "hit@10", "mrr@10",
    ]
