"""Missing-aware accounting for recorded verification resources."""

from math import fsum, isfinite, isnan
from numbers import Integral, Real

import pandas as pd

from .classification_metrics import select_first_valid

COUNT_FIELDS = (
    "input_tokens", "output_tokens", "thinking_tokens", "total_tokens",
    "retrieval_calls", "generation_calls",
)
LATENCY_FIELDS = ("latency_seconds", "pipeline_seconds")
RESOURCE_FIELDS = (*COUNT_FIELDS, *LATENCY_FIELDS)
SESSION_FIELDS = ("batch_seconds", "model_load_seconds")


def _observations(values: pd.Series, field: str, *, count: bool = False) -> list[int | float]:
    observed = []
    for value in values:
        if value is None or value is pd.NA:
            continue
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"{field} requires nonnegative numeric observations")
        if not isinstance(value, Integral):
            if isnan(value):
                continue
            if not isfinite(value):
                raise ValueError(f"{field} requires finite observations")
        if value < 0 or (count and value != int(value)):
            raise ValueError(f"Invalid {field} observation: {value!r}")
        observed.append(int(value) if count else float(value))
    return observed


def _summarize(observed: list[int | float], population: int, *, count: bool = False) -> dict:
    size = len(observed)
    total = (sum(observed) if count else fsum(observed)) if size else None
    return {
        "total_observations": population,
        "observed_count": size,
        "missing_count": population - size,
        "observation_rate": size / population if population else None,
        "recorded_total": total,
        "observed_mean": total / size if size else None,
    }


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    return numerator / denominator if numerator is not None and denominator else None


def evaluate_resources(attempts: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return first-valid selection and missing-aware summaries by field.

    Uses the classification attempt schema and chronology. Resource columns
    may be absent or contain None, pandas NA or numeric NaN. Counts require
    nonnegative integral values, while timings allow fractional seconds.
    All raw rows, including failures and post-success attempts, contribute to
    all-attempt accounting. Only the shared selected valid rows contribute
    to selected-valid accounting. Non-ok rows form the failed scope.

    The selected-valid mean uses observed selected-valid rows. Observed cost
    per completed record divides the all-attempt recorded total by the count
    of selected valid predictions. For timings this is an accounting measure
    in seconds, not an end-to-end latency measurement. Failure cost share
    uses the failed recorded total and all-attempt recorded total. All totals
    describe recorded observations only.
    """
    if not attempts.columns.is_unique:
        raise ValueError("Duplicate attempt columns")
    selected = select_first_valid(attempts)
    selected_valid = selected.loc[selected["valid"]]
    timed = attempts.reindex(columns=RESOURCE_FIELDS)
    failed = attempts.reindex(columns=["status"])["status"].ne("ok")
    selected_mask = attempts.reindex(columns=["attempt_index"])["attempt_index"].isin(
        selected_valid["attempt_index"]
    )
    summaries = {}
    for field in RESOURCE_FIELDS:
        values = timed[field]
        count = field in COUNT_FIELDS
        all_stats = _summarize(_observations(values, field, count=count), len(values), count=count)
        valid_stats = _summarize(
            _observations(values[selected_mask], field, count=count), len(selected_valid), count=count,
        )
        failed_stats = _summarize(
            _observations(values[failed], field, count=count), int(failed.sum()), count=count,
        )
        summaries[field] = {
            **all_stats,
            "selected_valid_observed_count": valid_stats["observed_count"],
            "selected_valid_total": valid_stats["recorded_total"],
            "mean_per_valid_prediction": valid_stats["observed_mean"],
            "observed_cost_per_completed_record": _ratio(all_stats["recorded_total"], len(selected_valid)),
            "failed_recorded_total": failed_stats["recorded_total"],
            "failed_missing_count": failed_stats["missing_count"],
            "observed_failure_cost_share": _ratio(failed_stats["recorded_total"], all_stats["recorded_total"]),
        }
    return selected, summaries


def summarize_latency_distribution(values: pd.Series) -> dict:
    """Summarize one timing column in one scope with linear percentiles."""
    observed = pd.Series(_observations(values, "latency"), dtype=float)
    percentiles = {"p50": 0.50, "p90": 0.90, "p95": 0.95}
    return {
        "observed_count": len(observed),
        "missing_count": len(values) - len(observed),
        "mean": float(observed.mean()) if len(observed) else None,
        **{
            key: float(observed.quantile(value, interpolation="linear")) if len(observed) else None
            for key, value in percentiles.items()
        },
        "max": float(observed.max()) if len(observed) else None,
    }


def evaluate_session_resources(sessions: pd.DataFrame) -> dict:
    """Summarize batch and load seconds separately, one row per session_id.

    IDs are unique nonblank strings. Timing columns may be absent. The sums
    describe recorded durations and exclude inter-session gaps. Batch and
    model load observations are kept apart so overlapping time is not counted
    twice as an experiment wall-clock total.
    """
    if not sessions.columns.is_unique:
        raise ValueError("Duplicate session columns")
    ids = sessions.reindex(columns=["session_id"])["session_id"]
    if not all(isinstance(value, str) and value.strip() for value in ids):
        raise ValueError("Invalid session IDs")
    if not ids.is_unique:
        raise ValueError("Duplicate session IDs")
    values = sessions.reindex(columns=SESSION_FIELDS)
    return {
        "session_count": len(sessions),
        **{
            field: _summarize(_observations(values[field], field), len(sessions))
            for field in SESSION_FIELDS
        },
    }
