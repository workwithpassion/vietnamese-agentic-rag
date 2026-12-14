"""Select attempts and score record-level fact verification classifications."""

from numbers import Integral

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

LABEL_ORDER = ("SUPPORTED", "REFUTED", "NEI")
_PREDICTION_COLUMNS = ("record_id", "status", "predicted_verdict")


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing and len(frame):
        raise ValueError(f"Missing required columns: {missing}")
    return frame.assign(**{column: pd.Series(dtype=object) for column in missing})


def _validate_ids(ids: pd.Series, name: str, *, unique: bool) -> None:
    if not all(isinstance(value, str) and value.strip() for value in ids):
        raise ValueError(f"Invalid record IDs in {name}")
    if unique and not ids.is_unique:
        raise ValueError(f"Duplicate record IDs in {name}")


def _valid_predictions(frame: pd.DataFrame) -> pd.Series:
    if not all(isinstance(value, str) and value.strip() for value in frame["status"]):
        raise ValueError("Invalid prediction status")
    successful = frame["status"].eq("ok")
    inconsistent = successful & ~frame["predicted_verdict"].isin(LABEL_ORDER)
    if inconsistent.any():
        ids = frame.loc[inconsistent, "record_id"].tolist()
        raise ValueError(f"Inconsistent successful predictions for record IDs: {ids}")
    return successful


def select_first_valid(attempts: pd.DataFrame) -> pd.DataFrame:
    """Select each record's earliest valid attempt or earliest failure.

    Inputs use record_id, status, predicted_verdict and attempt_index. The
    caller must supply a global chronological index with unique positive
    integers. Physical row order is irrelevant. Results are sorted by the
    selected indices, preserve attempt columns, and add a boolean valid column.
    Empty histories may omit the schema.

    Status 'ok' asserts upstream validation and requires a fixed verdict label.
    Other nonblank statuses represent failures, even if a label is present.
    Callers validate method-specific structured output, such as parsed verdict
    consistency and evidence IDs, before normalizing to this schema.
    Classification validity alone establishes neither semantic correctness nor
    citation validity. Selection uses only attempt data and leaves input intact.
    """
    attempts = _require_columns(attempts, (*_PREDICTION_COLUMNS, "attempt_index"))
    _validate_ids(attempts["record_id"], "attempts", unique=False)
    indices = attempts["attempt_index"]
    if not all(
        isinstance(value, Integral) and not isinstance(value, bool) and value > 0
        for value in indices
    ) or not indices.is_unique:
        raise ValueError("attempt_index must contain unique positive integers")

    ordered = attempts.assign(valid=_valid_predictions(attempts)).sort_values("attempt_index")
    first_attempts = ordered.drop_duplicates("record_id")
    first_valid = ordered.loc[ordered["valid"]].drop_duplicates("record_id")
    unresolved = first_attempts.loc[~first_attempts["record_id"].isin(first_valid["record_id"])]
    return pd.concat([first_valid, unresolved]).sort_values("attempt_index", ignore_index=True)


def evaluate_classification(
    gold: pd.DataFrame, selected: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Align selected predictions in gold order and score the planned workload.

    Gold requires record_id and verdict. Selected requires record_id, status
    and predicted_verdict, with the same status contract as select_first_valid.
    Both inputs require unique, nonblank string IDs and every selected ID must
    appear in gold. Empty inputs may omit the schema.

    The validated left join retains gold columns and adds status,
    predicted_verdict and _merge, attempted, valid and correct diagnostics.
    These three flags distinguish missing, unresolved, incorrect and correct
    outcomes. Gold must keep those output column names available.

    Classification scores and support use only valid predictions with fixed
    label order. With no valid rows, accuracy, macro F1 and per-class rates
    are None, and supports and the 3-by-3 confusion matrix are zero. Empty
    gold also yields zero counts and None for correct_over_planned. Nonempty
    gold with no correct predictions yields zero for correct_over_planned.
    """
    gold = _require_columns(gold, ("record_id", "verdict"))
    selected = _require_columns(selected, _PREDICTION_COLUMNS)
    _validate_ids(gold["record_id"], "gold", unique=True)
    _validate_ids(selected["record_id"], "selected predictions", unique=True)
    unexpected_ids = set(selected["record_id"]) - set(gold["record_id"])
    if unexpected_ids:
        raise ValueError(f"Unexpected prediction IDs: {sorted(unexpected_ids)}")
    if not gold["verdict"].isin(LABEL_ORDER).all():
        raise ValueError("Invalid gold labels")
    reserved = {"status", "predicted_verdict", "_merge", "attempted", "valid", "correct"}
    if reserved.intersection(gold.columns):
        raise ValueError("Gold contains reserved prediction diagnostic columns")

    predictions = selected.loc[:, list(_PREDICTION_COLUMNS)].assign(
        valid=_valid_predictions(selected),
    )
    aligned = gold.merge(
        predictions, on="record_id", how="left", validate="one_to_one",
        indicator=True, sort=False,
    )
    aligned["attempted"] = aligned["_merge"].eq("both")
    aligned["valid"] = aligned["valid"].eq(True)
    aligned["correct"] = aligned["valid"] & aligned["verdict"].eq(
        aligned["predicted_verdict"].astype(object)
    )

    planned = len(aligned)
    attempted = int(aligned["attempted"].sum())
    valid = int(aligned["valid"].sum())
    correct = int(aligned["correct"].sum())
    if valid:
        truth = aligned.loc[aligned["valid"], "verdict"]
        predicted = aligned.loc[aligned["valid"], "predicted_verdict"]
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, predicted, labels=LABEL_ORDER, average=None, zero_division=0,
        )
        per_class = {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for label, p, r, f, s in zip(LABEL_ORDER, precision, recall, f1, support, strict=True)
        }
        macro_f1 = float(f1.mean())
        matrix = confusion_matrix(truth, predicted, labels=LABEL_ORDER).tolist()
    else:
        per_class = {
            label: {"precision": None, "recall": None, "f1": None, "support": 0}
            for label in LABEL_ORDER
        }
        macro_f1 = None
        matrix = [[0] * len(LABEL_ORDER) for _ in LABEL_ORDER]

    return aligned, {
        "planned": planned,
        "attempted": attempted,
        "not_attempted": planned - attempted,
        "valid_predictions": valid,
        "unresolved_attempted": attempted - valid,
        "correct_predictions": correct,
        "valid_only_accuracy": correct / valid if valid else None,
        "valid_only_macro_f1": macro_f1,
        "correct_over_planned": correct / planned if planned else None,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "label_order": list(LABEL_ORDER),
    }
