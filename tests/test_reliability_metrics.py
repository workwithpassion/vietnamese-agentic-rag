import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from evaluation.reliability_metrics import evaluate_reliability


def frame(rows):
    return pd.DataFrame(rows, columns=["record_id", "attempt_index", "status", "predicted_verdict"])


def test_reliability_groups_chronology_and_all_invariants():
    gold = pd.DataFrame({"record_id": list("ABCDE"), "verdict": ["SUPPORTED"] * 5})
    attempts = frame([
        ("A", 8, "ok", "SUPPORTED"),
        ("B", 7, "ok", "SUPPORTED"),
        ("C", 6, "error", None),
        ("E", 5, "ok", "SUPPORTED"),
        ("C", 4, "error", None),
        ("B", 3, "ok", "NEI"),
        ("A", 2, "error", None),
        ("A", 1, "error", None),
    ])
    before = attempts.copy(), gold.copy()
    rows, metrics = evaluate_reliability(gold, attempts)
    assert rows["record_id"].tolist() == list("ABCDE")
    assert rows["first_attempt_index"].tolist() == [1, 3, 4, None, 5]
    assert rows["final_attempt_index"].tolist() == [8, 3, 4, None, 5]
    assert rows["recovered"].tolist() == [True, False, False, False, False]
    assert rows["unresolved_attempted"].tolist() == [False, False, True, False, False]
    assert metrics == {
        "planned": 5, "unique_attempted": 4, "not_attempted": 1, "total_attempts": 8,
        "failed_attempts": 4, "additional_attempts": 4, "first_attempt_success_count": 2,
        "first_attempt_failed_records": 2, "final_valid_predictions": 3, "recovered_records": 1,
        "unresolved_attempted": 1, "first_attempt_correct": 1, "final_correct": 2,
        "attempt_coverage": 4/5, "attempt_failure_rate": 4/8, "first_attempt_success_rate": 2/5,
        "final_completion_rate": 3/5, "recovery_rate": 1/2,
        "first_attempt_accuracy_all": 1/5, "final_accuracy_all": 2/5,
    }
    assert metrics["planned"] == metrics["unique_attempted"] + metrics["not_attempted"]
    assert metrics["unique_attempted"] == metrics["final_valid_predictions"] + metrics["unresolved_attempted"]
    assert metrics["final_valid_predictions"] == metrics["first_attempt_success_count"] + metrics["recovered_records"]
    assert metrics["first_attempt_failed_records"] == metrics["recovered_records"] + metrics["unresolved_attempted"]
    assert metrics["total_attempts"] == metrics["unique_attempted"] + metrics["additional_attempts"]
    assert_frame_equal(attempts, before[0])
    assert_frame_equal(gold, before[1])


def test_recovery_can_be_valid_and_incorrect():
    gold = pd.DataFrame({"record_id": ["A"], "verdict": ["SUPPORTED"]})
    rows, metrics = evaluate_reliability(gold, frame([("A", 1, "error", None), ("A", 2, "ok", "NEI")]))
    assert rows["recovered"].tolist() == [True]
    assert metrics["recovery_rate"] == metrics["final_completion_rate"] == 1
    assert metrics["final_accuracy_all"] == 0


def test_all_completed_with_no_first_attempt_failures():
    gold = pd.DataFrame({"record_id": ["A"], "verdict": ["NEI"]})
    _, metrics = evaluate_reliability(gold, frame([("A", 1, "ok", "NEI"), ("A", 2, "error", None)]))
    assert metrics["first_attempt_success_rate"] == metrics["final_completion_rate"] == 1
    assert metrics["attempt_failure_rate"] == 0.5
    assert metrics["recovery_rate"] is None


@pytest.mark.parametrize(("row", "message"), [
    (("A", 1, "ok", "NEI"), "attempt_index"),
    (("A", 0, "ok", "NEI"), "attempt_index"),
    (("B", 2, "ok", "NEI"), "Unexpected prediction IDs"),
    (("A", 2, "", None), "Invalid prediction status"),
    (("A", 2, "ok", "WRONG"), "Inconsistent successful predictions"),
])
def test_rejects_invalid_attempts_even_after_success(row, message):
    gold = pd.DataFrame({"record_id": ["A"], "verdict": ["NEI"]})
    with pytest.raises(ValueError, match=message):
        evaluate_reliability(gold, frame([("A", 1, "ok", "NEI"), row]))


def test_empty_workload_and_unattempted_workload():
    rows, metrics = evaluate_reliability(pd.DataFrame(), pd.DataFrame())
    assert rows.empty and metrics["planned"] == metrics["total_attempts"] == 0
    assert all(metrics[key] is None for key in (
        "attempt_coverage", "attempt_failure_rate", "first_attempt_success_rate", "final_completion_rate",
        "recovery_rate", "first_attempt_accuracy_all", "final_accuracy_all",
    ))
    gold = pd.DataFrame({"record_id": ["A"], "verdict": ["NEI"]})
    rows, metrics = evaluate_reliability(gold, pd.DataFrame())
    assert rows["attempt_count"].tolist() == [0]
    assert metrics["not_attempted"] == 1 and metrics["unresolved_attempted"] == 0
    assert metrics["attempt_coverage"] == 0 and metrics["attempt_failure_rate"] is None
