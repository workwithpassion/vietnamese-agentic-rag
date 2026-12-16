"""Offline tests for record alignment and conditional retrieval diagnosis."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from evaluation.diagnostics import diagnose_retrieval_classification


@pytest.fixture
def evaluation_rows():
    classification = pd.DataFrame([
        ("A", "S", True, True, True),
        ("B", "S", True, True, False),
        ("C", "S", True, True, True),
        ("D", "S", True, True, False),
        ("E", "S", True, False, False),
        ("F", None, False, False, False),
        ("G", None, True, True, True),
        ("H", "S", True, True, True),
    ], columns=["record_id", "source_document_id", "attempted", "valid", "correct"])
    retrieval = pd.DataFrame([
        ("G", False, pd.NA),
        ("E", True, True),
        ("C", True, False),
        ("A", True, True),
        ("D", True, False),
        ("B", True, True),
    ], columns=["record_id", "source_available", "source_hit"])
    return classification, retrieval


def test_all_groups_precedence_denominators_and_input_immutability(evaluation_rows):
    classification, retrieval = evaluation_rows
    before = (classification.copy(), retrieval.copy())

    aligned, summary = diagnose_retrieval_classification(classification, retrieval)

    assert aligned["record_id"].tolist() == classification["record_id"].tolist()
    assert aligned["diagnostic_group"].tolist() == [
        "hit_correct", "hit_incorrect", "miss_correct", "miss_incorrect",
        "unresolved_inference", "not_attempted", "source_unavailable", "retrieval_unobserved",
    ]
    assert aligned["retrieval_observed"].tolist() == [True, True, True, True, True, False, False, False]
    assert summary["group_counts"] == dict.fromkeys(aligned["diagnostic_group"], 1)
    assert summary["conditional_accuracy"] == {
        "hit": {"samples": 2, "correct_count": 1, "accuracy": 0.5},
        "miss": {"samples": 2, "correct_count": 1, "accuracy": 0.5},
    }
    assert summary["excluded_records"] == 4
    assert summary["exclusion_counts"] == {
        "unresolved_inference": 1, "not_attempted": 1, "source_unavailable": 1, "retrieval_unobserved": 1,
    }
    assert_frame_equal(classification, before[0])
    assert_frame_equal(retrieval, before[1])


@pytest.mark.parametrize(("column", "value"), [("attempted", False), ("valid", False), ("correct", 1), ("valid", None)])
def test_rejects_inconsistent_or_invalid_classification_flags(evaluation_rows, column, value):
    classification, retrieval = evaluation_rows
    first = classification.iloc[[0]].assign(**{column: value})
    with pytest.raises(ValueError, match="classification flags|Invalid boolean flags"):
        diagnose_retrieval_classification(first, retrieval.loc[retrieval["record_id"] == "A"])


@pytest.mark.parametrize(("record_id", "flags", "message"), [
    ("A", {"source_available": False}, "source_available"),
    ("A", {"source_available": None}, "source_available"),
    ("A", {"source_hit": "False"}, "source_hit"),
    ("A", {"source_hit": False, "retrieval_observed": False}, "retrieval_observed"),
    ("G", {"source_hit": True}, "source_hit"),
])
def test_rejects_inconsistent_or_invalid_retrieval_flags(evaluation_rows, record_id, flags, message):
    classification, retrieval = evaluation_rows
    retrieval = retrieval.loc[retrieval["record_id"] == record_id].assign(**flags)
    with pytest.raises(ValueError, match=message):
        diagnose_retrieval_classification(classification, retrieval)


@pytest.mark.parametrize(("record_id", "empty_group"), [("A", "miss"), ("C", "hit"), (None, "hit")])
def test_empty_conditionals_are_undefined(evaluation_rows, record_id, empty_group):
    classification, retrieval = evaluation_rows
    retrieval = retrieval.loc[retrieval["record_id"] == record_id]

    aligned, summary = diagnose_retrieval_classification(classification, retrieval)

    assert len(aligned) == len(classification)
    assert summary["conditional_accuracy"][empty_group] == {"samples": 0, "correct_count": 0, "accuracy": None}
    if record_id is None:
        assert summary["conditional_accuracy"]["miss"]["accuracy"] is None
        assert summary["excluded_records"] == len(classification)
        assert summary["exclusion_counts"]["retrieval_unobserved"] == 5


def test_rejects_bad_record_alignment(evaluation_rows):
    classification, retrieval = evaluation_rows
    with pytest.raises(ValueError, match="Duplicate record IDs"):
        diagnose_retrieval_classification(classification, pd.concat([retrieval, retrieval.iloc[:1]]))
    with pytest.raises(ValueError, match="Unexpected prediction IDs"):
        diagnose_retrieval_classification(classification, retrieval.assign(record_id=list("abcdef")))
    with pytest.raises(ValueError, match="Invalid record IDs"):
        diagnose_retrieval_classification(classification.iloc[:1].assign(record_id=None), retrieval)


def test_empty_planned_workload():
    aligned, summary = diagnose_retrieval_classification(pd.DataFrame(), pd.DataFrame())
    assert aligned.empty
    assert sum(summary["group_counts"].values()) == summary["excluded_records"] == 0
    assert summary["conditional_accuracy"]["hit"]["accuracy"] is None
    assert summary["conditional_accuracy"]["miss"]["accuracy"] is None
