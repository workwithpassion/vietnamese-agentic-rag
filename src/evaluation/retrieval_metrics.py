"""Source evidence hit rates and reciprocal rank on the official dev split."""

from collections.abc import Sequence

import pandas as pd

TOP_K_VALUES = (1, 3, 5, 10)
MAX_K = TOP_K_VALUES[-1]


def find_source_rank(source_document_id: str | None, retrieved_ids: Sequence[str]) -> int | None:
    if pd.isna(source_document_id):
        return None
    return next((rank for rank, doc_id in enumerate(retrieved_ids, 1) if doc_id == source_document_id), None)


def evaluate_retrieval(
    gold_records: pd.DataFrame, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, list[dict]]:
    """Join every prediction by record ID, then score the six validated scopes."""
    for name, frame in (("gold", gold_records), ("predictions", predictions)):
        ids = frame["record_id"]
        if not all(isinstance(record_id, str) and record_id.strip() for record_id in ids):
            raise ValueError(f"Invalid record IDs in {name}")
        if not ids.is_unique:
            raise ValueError(f"Duplicate record IDs in {name}")
    gold_ids = set(gold_records["record_id"])
    predicted_ids = set(predictions["record_id"])
    if gold_ids != predicted_ids:
        missing = sorted(gold_ids - predicted_ids)
        unexpected = sorted(predicted_ids - gold_ids)
        raise ValueError(f"Missing prediction IDs: {missing[:5]}; unexpected IDs: {unexpected[:5]}")

    ranked = gold_records.merge(predictions[["record_id", "retrieved_ids"]], on="record_id",
                                how="left", validate="one_to_one", sort=False)
    ranks = [
        find_source_rank(row.source_document_id, row.retrieved_ids)
        for row in ranked.itertuples(index=False)
    ]
    ranked["source_rank"] = pd.array(ranks, dtype="Int64")
    ranked["source_available"] = ranked["source_document_id"].notna()
    ranked["reciprocal_rank"] = [
        1.0 / rank if rank is not None and rank <= MAX_K else 0.0
        for rank in ranks
    ]

    available = ranked.loc[ranked["source_available"]]
    scopes = {
        "all_dev": ranked,
        "available_dev": available,
        "available_supported_refuted": available.loc[available["verdict"].isin(("SUPPORTED", "REFUTED"))],
        "available_supported": available.loc[available["verdict"].eq("SUPPORTED")],
        "available_refuted": available.loc[available["verdict"].eq("REFUTED")],
        "available_nei": available.loc[available["verdict"].eq("NEI")],
    }
    summaries = []
    for scope, frame in scopes.items():
        count = len(frame)
        summary = {"scope": scope, "num_samples": count}
        for k in TOP_K_VALUES:
            hits = int(frame["source_rank"].le(k).fillna(False).sum())
            summary[f"hits@{k}"] = hits
            summary[f"hit@{k}"] = hits / count if count else None
        summary["mrr@10"] = float(frame["reciprocal_rank"].mean()) if count else None
        summaries.append(summary)
    return ranked, summaries
