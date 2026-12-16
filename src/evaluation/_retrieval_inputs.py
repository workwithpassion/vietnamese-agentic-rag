"""Validated left alignment and input checks for retrieval-related evaluation."""

from collections.abc import Sequence

import pandas as pd


def require_columns(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    if not frame.columns.is_unique:
        raise ValueError("Duplicate input columns")
    missing = [column for column in columns if column not in frame.columns]
    if missing and len(frame):
        raise ValueError(f"Missing required columns: {missing}")
    return frame.assign(**{column: pd.Series(dtype=object) for column in missing}) if missing else frame


def align_records(
    gold: pd.DataFrame, predictions: pd.DataFrame, *, require_complete: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    for name, frame in (("gold", gold), ("predictions", predictions)):
        ids = frame["record_id"]
        if not all(isinstance(value, str) and value.strip() for value in ids):
            raise ValueError(f"Invalid record IDs in {name}")
        if not ids.is_unique:
            raise ValueError(f"Duplicate record IDs in {name}")

    gold_ids = set(gold["record_id"])
    predicted_ids = set(predictions["record_id"])
    unexpected = sorted(predicted_ids - gold_ids)
    if require_complete and gold_ids != predicted_ids:
        missing = sorted(gold_ids - predicted_ids)
        raise ValueError(f"Missing prediction IDs: {missing[:5]}; unexpected IDs: {unexpected[:5]}")
    if unexpected:
        raise ValueError(f"Unexpected prediction IDs: {unexpected[:5]}")

    aligned = gold.merge(
        predictions, on="record_id", how="left", validate="one_to_one",
        sort=False, indicator="_evaluation_merge",
    )
    observed = aligned.pop("_evaluation_merge").eq("both")
    return aligned, observed


def source_availability(source_ids: pd.Series) -> pd.Series:
    if not all(isinstance(value, str) and value.strip() for value in source_ids.dropna()):
        raise ValueError("Invalid source document IDs")
    return source_ids.notna()


def validate_retrieved_ids(ids: object) -> None:
    if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes, bytearray)):
        raise TypeError("retrieved_ids must be an ordered sequence of document IDs")
    if not all(isinstance(value, str) and value.strip() for value in ids):
        raise ValueError("Invalid document IDs in retrieved_ids")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate document IDs in retrieved_ids")
