"""Observational retrieval and classification diagnostics for one ranking."""

import pandas as pd
from pandas.api.types import is_bool

from ._retrieval_inputs import align_records, require_columns, source_availability

DIAGNOSTIC_GROUPS = (
    "hit_correct", "hit_incorrect", "miss_correct", "miss_incorrect",
    "unresolved_inference", "not_attempted", "source_unavailable", "retrieval_unobserved",
)


def diagnose_retrieval_classification(
    classification_rows: pd.DataFrame, retrieval_rows: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Align retrieval with all planned records from classification.

    Classification rows supply record_id, source_document_id, and boolean
    attempted, valid, and correct flags. Retrieval rows supply record_id and
    source_available plus a nullable source_hit at the recorded depth. An
    absent retrieval row or null source_hit indicates unobserved retrieval.
    When provided, retrieval_observed must agree with source_hit presence.

    Group precedence is not attempted, unresolved inference, unavailable
    source, unobserved retrieval, then observed source hit/miss and prediction
    correctness. Conditional accuracy uses only the last four hit/miss groups.
    Exclusion counts use the same precedence and each record contributes once.
    """
    classification = require_columns(
        classification_rows, ("record_id", "source_document_id", "attempted", "valid", "correct"),
    )
    retrieval = require_columns(retrieval_rows, ("record_id", "source_available", "source_hit"))
    for name in ("attempted", "valid", "correct"):
        _check_boolean(classification[name])
    _check_boolean(retrieval["source_available"])
    _check_boolean(retrieval["source_hit"].dropna())
    if "retrieval_observed" in retrieval:
        _check_boolean(retrieval["retrieval_observed"])
        if retrieval["retrieval_observed"].ne(retrieval["source_hit"].notna()).any():
            raise ValueError("Inconsistent retrieval_observed and source_hit flags")

    attempted = classification["attempted"].astype(bool)
    valid = classification["valid"].astype(bool)
    correct = classification["correct"].astype(bool)
    if (valid & ~attempted).any() or (correct & ~valid).any():
        raise ValueError("Inconsistent classification flags: correct requires valid, and valid requires attempted")

    retrieval = retrieval[["record_id", "source_available", "source_hit"]].rename(
        columns={"source_available": "_recorded_source_available"},
    )
    aligned, matched = align_records(classification, retrieval)
    available = source_availability(aligned["source_document_id"])
    if aligned.loc[matched, "_recorded_source_available"].ne(available.loc[matched]).any():
        raise ValueError("Inconsistent source_available flag for gold source document")
    aligned = aligned.drop(columns="_recorded_source_available")
    aligned["source_available"] = available
    aligned["source_hit"] = aligned["source_hit"].astype("boolean")
    aligned["retrieval_observed"] = aligned["source_hit"].notna()
    if (aligned["source_hit"].fillna(False) & ~available).any():
        raise ValueError("Inconsistent source_hit flag for unavailable source")

    aligned["diagnostic_group"] = [_diagnostic_group(row) for row in aligned.itertuples(index=False)]
    counts = aligned["diagnostic_group"].value_counts().reindex(DIAGNOSTIC_GROUPS, fill_value=0).to_dict()
    conditional = {}
    for outcome in ("hit", "miss"):
        correct_count = counts[f"{outcome}_correct"]
        samples = correct_count + counts[f"{outcome}_incorrect"]
        conditional[outcome] = {
            "samples": samples,
            "correct_count": correct_count,
            "accuracy": correct_count / samples if samples else None,
        }
    exclusions = {group: counts[group] for group in DIAGNOSTIC_GROUPS[4:]}
    return aligned, {
        "group_counts": counts,
        "conditional_accuracy": conditional,
        "excluded_records": sum(exclusions.values()),
        "exclusion_counts": exclusions,
    }


def _check_boolean(flags: pd.Series) -> None:
    if not all(map(is_bool, flags)):
        raise ValueError(f"Invalid boolean flags in {flags.name}")


def _diagnostic_group(row) -> str:
    if not row.attempted:
        return "not_attempted"
    if not row.valid:
        return "unresolved_inference"
    if not row.source_available:
        return "source_unavailable"
    if not row.retrieval_observed:
        return "retrieval_unobserved"
    if row.source_hit:
        return "hit_correct" if row.correct else "hit_incorrect"
    return "miss_correct" if row.correct else "miss_incorrect"
