"""Record-level reliability from chronological verification attempt histories."""

import pandas as pd

from .classification_metrics import evaluate_classification, select_first_valid


def evaluate_reliability(gold: pd.DataFrame, attempts: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return planned-order diagnostics and reliability counts and rates.

    Gold and attempts use the classification contracts. Every raw attempt
    passes first-valid validation before the first and final views are
    scored against gold. Both views retain incorrect valid predictions.
    Attempt coverage, success, completion and accuracy use planned records.
    Attempt failure uses raw attempts. Recovery uses attempted records with
    an invalid first attempt. A zero denominator yields None.
    """
    if not gold.columns.is_unique or not attempts.columns.is_unique:
        raise ValueError("Duplicate gold or attempt columns")
    selected = select_first_valid(attempts)
    if selected.empty:
        selected = selected.astype({"record_id": object})
        first = selected
    else:
        first = attempts.sort_values("attempt_index").drop_duplicates("record_id")
    if gold.empty and "record_id" in gold:
        gold = gold.astype({"record_id": object})
    first_rows, first_stats = evaluate_classification(gold, first)
    final_rows, final_stats = evaluate_classification(gold, selected)

    rows = final_rows[["record_id", "verdict", "attempted"]].copy()
    for name, aligned, chosen in (("first", first_rows, first), ("final", final_rows, selected)):
        indices = chosen.set_index("record_id")["attempt_index"].to_dict()
        rows[f"{name}_attempt_index"] = pd.Series(
            [indices.get(record_id) for record_id in rows["record_id"]], dtype=object,
        )
        for field in ("status", "predicted_verdict", "valid", "correct"):
            rows[f"{name}_{field}"] = aligned[field]

    attempt_counts = attempts.reindex(columns=["record_id"]).groupby("record_id").size()
    rows["attempt_count"] = rows["record_id"].map(attempt_counts).fillna(0).astype(int)
    rows["first_failed"] = rows["attempted"] & ~rows["first_valid"]
    rows["recovered"] = rows["first_failed"] & rows["final_valid"]
    rows["unresolved_attempted"] = rows["attempted"] & ~rows["final_valid"]

    planned, attempted = final_stats["planned"], final_stats["attempted"]
    total = len(attempts)
    failed = int(attempts.reindex(columns=["status"])["status"].ne("ok").sum())
    first_valid, final_valid = first_stats["valid_predictions"], final_stats["valid_predictions"]
    first_failed, recovered = int(rows["first_failed"].sum()), int(rows["recovered"].sum())
    additional = int((attempt_counts - 1).sum())
    not_attempted = final_stats["not_attempted"]
    unresolved = final_stats["unresolved_attempted"]
    if (
        planned != attempted + not_attempted
        or attempted != final_valid + unresolved
        or final_valid != first_valid + recovered
        or first_failed != recovered + unresolved
        or total != attempted + additional
    ):
        raise RuntimeError("Reliability counts violate attempt accounting invariants")

    return rows, {
        "planned": planned,
        "unique_attempted": attempted,
        "not_attempted": not_attempted,
        "total_attempts": total,
        "failed_attempts": failed,
        "additional_attempts": additional,
        "first_attempt_success_count": first_valid,
        "first_attempt_failed_records": first_failed,
        "final_valid_predictions": final_valid,
        "recovered_records": recovered,
        "unresolved_attempted": unresolved,
        "first_attempt_correct": first_stats["correct_predictions"],
        "final_correct": final_stats["correct_predictions"],
        "attempt_coverage": attempted / planned if planned else None,
        "attempt_failure_rate": failed / total if total else None,
        "first_attempt_success_rate": first_valid / planned if planned else None,
        "final_completion_rate": final_valid / planned if planned else None,
        "recovery_rate": recovered / first_failed if first_failed else None,
        "first_attempt_accuracy_all": first_stats["correct_over_planned"],
        "final_accuracy_all": final_stats["correct_over_planned"],
    }
