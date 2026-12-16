"""Offline citation schema, contract, and denominator tests."""

import pandas as pd
import pytest

from evaluation.citation_metrics import evaluate_citations


def _prediction(record_id, verdict, evidence_ids, *, status="ok"):
    return {
        "record_id": record_id,
        "status": status,
        "parsed": {"verdict": verdict, "explanation": "demo", "evidence_ids": evidence_ids},
        "retrieved_ids": ["S", "R"],
    }


def test_audits_schema_citation_contract_and_source_matching_separately():
    gold = pd.DataFrame({
        "record_id": [
            "supported", "refuted", "nei", "no_source", "unknown",
            "missing_evidence", "invalid_nei", "malformed", "failed", "missing_prediction",
        ],
        "source_document_id": ["S", "S", "S", None, "S", "S", "S", "S", "S", "S"],
    })
    selected = pd.DataFrame([
        _prediction("unknown", "SUPPORTED", ["X"]),
        _prediction("malformed", "SUPPORTED", ["S", 1]),
        _prediction("nei", "NEI", []),
        _prediction("failed", "SUPPORTED", ["S"], status="error"),
        _prediction("refuted", "REFUTED", ["R"]),
        _prediction("no_source", "REFUTED", ["R"]),
        _prediction("missing_evidence", "REFUTED", []),
        _prediction("supported", "SUPPORTED", ["S", "S", "R"]),
        _prediction("invalid_nei", "NEI", ["S"]),
    ])

    audited, scores = evaluate_citations(gold, selected)

    assert audited["record_id"].tolist() == gold["record_id"].tolist()
    rows = audited.set_index("record_id")
    assert rows["structured_output_valid"].tolist() == [
        True, True, True, True, True, True, True, False, pd.NA, pd.NA,
    ]
    assert rows["citation_contract_valid"].tolist() == [
        True, True, True, True, False, False, False, pd.NA, pd.NA, pd.NA,
    ]
    assert rows.loc["unknown", "validation_error"] == "unknown_evidence_ids"
    assert rows.loc["missing_evidence", "validation_error"] == "missing_evidence_ids"
    assert rows.loc["invalid_nei", "validation_error"] == "nei_requires_empty_evidence_ids"
    assert rows.loc["malformed", "validation_error"] == "invalid_structured_output"
    assert rows.loc["supported", "raw_cited_count"] == 3
    assert rows.loc["supported", "distinct_cited_count"] == 2
    assert rows.loc["supported", "source_cited"]
    assert not rows.loc["refuted", "source_cited"]
    assert pd.isna(rows.loc["no_source", "source_cited"])
    assert rows.loc["invalid_nei", "source_cited"]
    assert rows.index[rows["source_citation_eligible"]].tolist() == ["supported", "refuted"]
    assert rows.loc["failed", "prediction_observed"]
    assert not rows.loc["missing_prediction", "prediction_observed"]
    assert scores == {
        "checked_predictions": 7,
        "citation_valid_count": 4,
        "citation_invalid_count": 3,
        "citation_valid_rate": 4/7,
        "total_cited_ids": 7,
        "eligible_source_citation_predictions": 2,
        "source_cited_count": 1,
        "source_citation_hit_rate": 1/2,
        "mean_cited_documents_valid": 1.0,
    }


@pytest.mark.parametrize("has_gold", [True, False])
def test_empty_evaluation_population(has_gold):
    gold = pd.DataFrame({"record_id": ["A"], "source_document_id": ["S"]}) if has_gold else pd.DataFrame()

    audited, scores = evaluate_citations(gold, pd.DataFrame())

    assert len(audited) == int(has_gold)
    assert scores == {
        "checked_predictions": 0,
        "citation_valid_count": 0,
        "citation_invalid_count": 0,
        "citation_valid_rate": None,
        "total_cited_ids": 0,
        "eligible_source_citation_predictions": 0,
        "source_cited_count": 0,
        "source_citation_hit_rate": None,
        "mean_cited_documents_valid": None,
    }


def test_valid_nei_without_retrieved_documents_counts_as_citation_contract_success():
    gold = pd.DataFrame({"record_id": ["A"], "source_document_id": ["S"]})
    selected = pd.DataFrame([_prediction("A", "NEI", [])]).assign(retrieved_ids=[[]])

    _, scores = evaluate_citations(gold, selected)

    assert scores["checked_predictions"] == scores["citation_valid_count"] == 1
    assert scores["citation_valid_rate"] == 1
    assert scores["mean_cited_documents_valid"] == 0
    assert scores["source_citation_hit_rate"] is None


def test_all_checked_predictions_with_invalid_citations():
    gold = pd.DataFrame({"record_id": ["A"], "source_document_id": ["S"]})
    selected = pd.DataFrame([_prediction("A", "SUPPORTED", ["X"])])

    _, scores = evaluate_citations(gold, selected)

    assert scores["checked_predictions"] == scores["citation_invalid_count"] == 1
    assert scores["citation_valid_rate"] == 0
    assert scores["mean_cited_documents_valid"] is None
    assert scores["source_citation_hit_rate"] is None


def test_citation_alignment_rejects_duplicate_and_unexpected_ids():
    gold = pd.DataFrame({"record_id": ["A"], "source_document_id": ["S"]})
    selected = pd.DataFrame([_prediction("A", "NEI", [])])
    with pytest.raises(ValueError, match="Duplicate record IDs"):
        evaluate_citations(gold, pd.concat([selected, selected]))
    with pytest.raises(ValueError, match="Unexpected prediction IDs"):
        evaluate_citations(gold, selected.assign(record_id="B"))
