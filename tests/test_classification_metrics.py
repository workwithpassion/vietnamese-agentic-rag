import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from evaluation.classification_metrics import (
    evaluate_classification,
    select_first_valid,
)


def test_aligns_shuffled_predictions_and_distinguishes_outcomes():
    gold = pd.DataFrame({
        "record_id": ["correct", "incorrect", "missing", "failed", "invalid"],
        "verdict": ["NEI", "REFUTED", "NEI", "SUPPORTED", "NEI"],
    })
    selected = pd.DataFrame({
        "record_id": ["failed", "incorrect", "invalid", "correct"],
        "status": ["error", "ok", "invalid_output", "ok"],
        "predicted_verdict": [None, "SUPPORTED", "NEI", "NEI"],
    })

    aligned, metrics = evaluate_classification(gold, selected)

    assert aligned["record_id"].tolist() == gold["record_id"].tolist()
    assert aligned[["attempted", "valid", "correct"]].values.tolist() == [
        [True, True, True],
        [True, True, False],
        [False, False, False],
        [True, False, False],
        [True, False, False],
    ]
    assert metrics == {
        "planned": 5,
        "attempted": 4,
        "not_attempted": 1,
        "valid_predictions": 2,
        "unresolved_attempted": 2,
        "correct_predictions": 1,
        "valid_only_accuracy": 0.5,
        "valid_only_macro_f1": 1 / 3,
        "correct_over_planned": 0.2,
        "per_class": {
            "SUPPORTED": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
            "REFUTED": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1},
            "NEI": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1},
        },
        "confusion_matrix": [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
        "label_order": ["SUPPORTED", "REFUTED", "NEI"],
    }


def test_selects_first_valid_or_first_failed_in_explicit_order():
    attempts = pd.DataFrame({
        "record_id": ["A", "B", "C", "A", "B", "C", "A"],
        "attempt_index": [7, 5, 6, 1, 2, 3, 4],
        "status": ["ok", "error", "error", "error", "ok", "invalid_output", "ok"],
        "predicted_verdict": ["REFUTED", None, None, None, "NEI", "NEI", "SUPPORTED"],
        "session": ["resume", "resume", "resume", "initial", "initial", "initial", "initial"],
    })

    selected = select_first_valid(attempts)

    assert selected["record_id"].tolist() == ["B", "C", "A"]
    assert selected["attempt_index"].tolist() == [2, 3, 4]
    assert selected["valid"].tolist() == [True, False, True]
    assert selected["predicted_verdict"].tolist() == ["NEI", "NEI", "SUPPORTED"]
    assert selected["session"].tolist() == ["initial"] * 3


@pytest.mark.parametrize(
    ("gold_ids", "attempted_ids"), [(["A", "B"], ["A", "B"]), (["A"], []), ([], [])],
    ids=["all-failed", "no-attempts", "empty-gold"],
)
def test_empty_and_all_failed(gold_ids, attempted_ids):
    gold = pd.DataFrame({"record_id": gold_ids, "verdict": ["NEI"] * len(gold_ids)})
    attempts = pd.DataFrame([
        {"record_id": id_, "status": "error", "predicted_verdict": None, "attempt_index": index}
        for index, id_ in enumerate(attempted_ids, start=1)
    ])

    selected = select_first_valid(attempts)
    aligned, metrics = evaluate_classification(gold if gold_ids else pd.DataFrame(), selected)

    assert aligned["record_id"].tolist() == gold_ids
    assert metrics["planned"] == len(gold_ids)
    assert metrics["attempted"] == metrics["unresolved_attempted"] == len(attempted_ids)
    assert metrics["not_attempted"] == len(gold_ids) - len(attempted_ids)
    assert metrics["valid_predictions"] == metrics["correct_predictions"] == 0
    assert metrics["valid_only_accuracy"] is metrics["valid_only_macro_f1"] is None
    assert metrics["correct_over_planned"] == (0.0 if gold_ids else None)
    assert metrics["confusion_matrix"] == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert all(
        values == {"precision": None, "recall": None, "f1": None, "support": 0}
        for values in metrics["per_class"].values()
    )


@pytest.fixture
def valid_inputs():
    gold = pd.DataFrame({"record_id": ["A"], "verdict": ["SUPPORTED"]})
    attempts = pd.DataFrame({
        "record_id": ["A"], "status": ["ok"], "predicted_verdict": ["SUPPORTED"],
        "attempt_index": [1],
    })
    return gold, attempts


def test_input_immutability_and_gold_metadata(valid_inputs):
    gold, attempts = valid_inputs
    gold["source_document_id"] = ["S0001"]
    attempts["valid"] = False
    gold_before = gold.copy()
    attempts_before = attempts.copy()
    selected = select_first_valid(attempts)
    selected_before = selected.copy()

    aligned, _ = evaluate_classification(gold, selected)

    assert aligned["source_document_id"].tolist() == ["S0001"]
    assert aligned["correct"].tolist() == [True]
    assert_frame_equal(gold, gold_before)
    assert_frame_equal(attempts, attempts_before)
    assert_frame_equal(selected, selected_before)


@pytest.mark.parametrize("record_id", ["", "  ", None, 42, ["A"]])
def test_rejects_invalid_record_ids(valid_inputs, record_id):
    gold, attempts = valid_inputs
    bad_gold = gold.assign(record_id=[record_id])
    bad_attempts = attempts.assign(record_id=[record_id])

    with pytest.raises(ValueError, match="Invalid record IDs in gold"):
        evaluate_classification(bad_gold, attempts)
    with pytest.raises(ValueError, match="Invalid record IDs in attempts"):
        select_first_valid(bad_attempts)
    with pytest.raises(ValueError, match="Invalid record IDs in selected"):
        evaluate_classification(gold, bad_attempts)


def test_rejects_duplicate_and_unexpected_ids(valid_inputs):
    gold, attempts = valid_inputs
    with pytest.raises(ValueError, match="Duplicate record IDs in selected"):
        evaluate_classification(gold, pd.concat([attempts, attempts]))
    with pytest.raises(ValueError, match="Duplicate record IDs in gold"):
        evaluate_classification(pd.concat([gold, gold]), attempts)
    with pytest.raises(ValueError, match="Unexpected prediction IDs"):
        evaluate_classification(gold, attempts.assign(record_id="B"))
    with pytest.raises(ValueError, match="Unexpected prediction IDs"):
        evaluate_classification(pd.DataFrame(), attempts)


@pytest.mark.parametrize("label", [None, "UNKNOWN", "supported"])
def test_rejects_invalid_gold_labels(valid_inputs, label):
    gold, attempts = valid_inputs
    with pytest.raises(ValueError, match="Invalid gold labels"):
        evaluate_classification(gold.assign(verdict=label), attempts)


@pytest.mark.parametrize("label", [None, "UNKNOWN", "nei"])
def test_rejects_inconsistent_success_even_after_a_valid_attempt(valid_inputs, label):
    gold, attempts = valid_inputs
    invalid = attempts.assign(predicted_verdict=label, attempt_index=2)
    with pytest.raises(ValueError, match="Inconsistent successful predictions"):
        select_first_valid(pd.concat([attempts, invalid]))
    with pytest.raises(ValueError, match="Inconsistent successful predictions"):
        evaluate_classification(gold, invalid)


@pytest.mark.parametrize("indices", [[1, 1], [True, 2], [0, 2], [-1, 2], [None, 2], ["1", 2], [1.5, 2]])
def test_rejects_invalid_or_ambiguous_chronology(valid_inputs, indices):
    _, attempts = valid_inputs
    second = attempts.assign(record_id="B")
    history = pd.concat([attempts, second], ignore_index=True).assign(attempt_index=indices)
    with pytest.raises(ValueError, match="unique positive integers"):
        select_first_valid(history)


def test_rejects_missing_order_and_invalid_status(valid_inputs):
    gold, attempts = valid_inputs
    with pytest.raises(ValueError, match="Missing required columns.*attempt_index"):
        select_first_valid(attempts.drop(columns="attempt_index"))
    with pytest.raises(ValueError, match="Invalid prediction status"):
        evaluate_classification(gold, attempts.assign(status=None))


def test_per_class_metrics_use_valid_rows_and_fixed_axis_order():
    gold = pd.DataFrame({
        "record_id": ["A", "B", "C", "D", "E"],
        "verdict": ["SUPPORTED", "SUPPORTED", "REFUTED", "REFUTED", "NEI"],
    })
    selected = pd.DataFrame({
        "record_id": ["A", "B", "C", "D"],
        "status": ["ok"] * 4,
        "predicted_verdict": ["SUPPORTED", "REFUTED", "REFUTED", "REFUTED"],
    })
    _, metrics = evaluate_classification(
        gold.astype({"verdict": "category"}), selected.astype({"predicted_verdict": "category"})
    )

    assert list(metrics["per_class"]) == metrics["label_order"] == ["SUPPORTED", "REFUTED", "NEI"]
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    assert metrics["per_class"]["SUPPORTED"] == pytest.approx({
        "precision": 1, "recall": 1 / 2, "f1": 2 / 3, "support": 2,
    })
    assert metrics["per_class"]["REFUTED"] == pytest.approx({
        "precision": 2 / 3, "recall": 1, "f1": 4 / 5, "support": 2,
    })
    assert metrics["per_class"]["NEI"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
