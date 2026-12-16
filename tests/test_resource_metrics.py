import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from evaluation.resource_metrics import (
    RESOURCE_FIELDS,
    evaluate_resources,
    evaluate_session_resources,
    summarize_latency_distribution,
)


def attempts(rows):
    return pd.DataFrame(rows, columns=["record_id", "attempt_index", "status", "predicted_verdict", "total_tokens"])


def test_scopes_keep_failures_retries_and_post_success_attempts():
    raw = attempts([
        ("A", 5, "error", None, 7),
        ("A", 4, "ok", "SUPPORTED", 12),
        ("B", 3, "ok", "REFUTED", 0),
        ("A", 2, "ok", "NEI", 20),
        ("A", 1, "error", None, None),
    ])
    raw["latency_seconds"] = [0.1, 1.2, 0.0, 1.5, None]
    before = raw.copy()
    selected, scores = evaluate_resources(raw)
    assert selected["attempt_index"].tolist() == [2, 3]
    assert scores["total_tokens"] == {
        "total_observations": 5, "observed_count": 4, "missing_count": 1,
        "observation_rate": 4/5, "recorded_total": 39, "observed_mean": 39/4,
        "selected_valid_observed_count": 2, "selected_valid_total": 20,
        "mean_per_valid_prediction": 10, "observed_cost_per_completed_record": 39/2,
        "failed_recorded_total": 7, "failed_missing_count": 1, "observed_failure_cost_share": 7/39,
    }
    assert isinstance(scores["total_tokens"]["recorded_total"], int)
    assert scores["latency_seconds"]["recorded_total"] == pytest.approx(2.8)
    assert scores["pipeline_seconds"]["recorded_total"] is None
    assert scores["thinking_tokens"]["missing_count"] == 5
    assert_frame_equal(raw, before)


def test_complete_and_zero_observations():
    raw = attempts([("A", 1, "error", None, 0), ("B", 2, "ok", "NEI", 0)])
    for field in RESOURCE_FIELDS:
        raw[field] = 0.0
    _, scores = evaluate_resources(raw)
    for field in RESOURCE_FIELDS:
        stat = scores[field]
        assert stat["observation_rate"] == 1
        assert stat["recorded_total"] == stat["failed_recorded_total"] == stat["selected_valid_total"] == 0
        assert stat["observed_failure_cost_share"] is None


def test_empty_input_and_all_missing():
    selected, scores = evaluate_resources(pd.DataFrame())
    assert selected.empty
    assert all(metric["total_observations"] == 0 and metric["observation_rate"] is None
               and metric["recorded_total"] is None for metric in scores.values())
    _, scores = evaluate_resources(attempts([("A", 1, "error", None, float("nan"))]))
    stat = scores["total_tokens"]
    assert stat["missing_count"] == stat["failed_missing_count"] == 1
    assert stat["observation_rate"] == 0
    assert stat["observed_mean"] is stat["observed_cost_per_completed_record"] is None


def test_no_completed_records_or_no_observed_selected_cost():
    raw = attempts([("A", 1, "error", None, 3)])
    _, scores = evaluate_resources(raw)
    assert scores["total_tokens"]["observed_cost_per_completed_record"] is None
    raw = pd.concat([raw, attempts([("A", 2, "ok", "NEI", None)])], ignore_index=True)
    _, scores = evaluate_resources(raw)
    assert scores["total_tokens"]["observed_cost_per_completed_record"] == 3
    assert scores["total_tokens"]["mean_per_valid_prediction"] is None


@pytest.mark.parametrize(("value", "error"), [
    (-1, ValueError), (float("inf"), ValueError), (-float("inf"), ValueError),
    ("700", TypeError), ("NaN", TypeError), (True, TypeError), (700.5, ValueError),
])
def test_rejects_invalid_count_values(value, error):
    with pytest.raises(error, match="total_tokens"):
        evaluate_resources(attempts([("A", 1, "ok", "NEI", value)]))


def test_validates_post_success_invalid_resources_and_does_not_infer_token_fields():
    raw = attempts([("A", 1, "ok", "NEI", None), ("A", 2, "error", None, None)])
    raw["input_tokens"] = [700.0, 0.0]
    raw["output_tokens"] = [6, 0]
    _, scores = evaluate_resources(raw)
    assert scores["input_tokens"]["recorded_total"] == 700
    assert scores["total_tokens"]["recorded_total"] is scores["thinking_tokens"]["recorded_total"] is None
    raw["generation_calls"] = [1.0, -0.5]
    with pytest.raises(ValueError, match="generation_calls"):
        evaluate_resources(raw)


def test_latency_linear_interpolation_and_missing():
    summary = summarize_latency_distribution(pd.Series([4.5, 0.5, None]))
    assert summary == pytest.approx({
        "observed_count": 2, "missing_count": 1, "mean": 2.5,
        "p50": 2.5, "p90": 4.1, "p95": 4.3, "max": 4.5,
    })
    summary = summarize_latency_distribution(pd.Series([None, pd.NA]))
    assert summary == {
        "observed_count": 0, "missing_count": 2, "mean": None,
        "p50": None, "p90": None, "p95": None, "max": None,
    }


def test_session_timing_observations_are_independent():
    raw = pd.DataFrame({
        "session_id": ["initial", "resume"],
        "batch_seconds": [3.5, None],
        "model_load_seconds": [1.5, 0],
    })
    before = raw.copy()
    scores = evaluate_session_resources(raw)
    assert scores["session_count"] == 2
    assert scores["batch_seconds"]["recorded_total"] == 3.5
    assert scores["batch_seconds"]["missing_count"] == 1
    assert scores["model_load_seconds"]["recorded_total"] == 1.5
    assert scores["model_load_seconds"]["observed_count"] == 2
    assert_frame_equal(raw, before)
    with pytest.raises(ValueError, match="Duplicate session IDs"):
        evaluate_session_resources(pd.concat([raw, raw]))
