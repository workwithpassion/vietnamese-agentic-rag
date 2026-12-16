"""Source evidence hit rates and reciprocal rank on the official dev split."""

from collections.abc import Sequence
from numbers import Integral

import pandas as pd

from ._retrieval_inputs import (
    align_records,
    require_columns,
    source_availability,
    validate_retrieved_ids,
)
from .classification_metrics import LABEL_ORDER

TOP_K_VALUES = (1, 3, 5, 10)
MAX_K = TOP_K_VALUES[-1]


def find_source_rank(source_document_id: str | None, retrieved_ids: Sequence[str]) -> int | None:
    if pd.isna(source_document_id):
        return None
    return next((rank for rank, doc_id in enumerate(retrieved_ids, 1) if doc_id == source_document_id), None)


def evaluate_retrieval(
    gold_records: pd.DataFrame, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, list[dict]]:
    """Preserve the strict BM25 interface, six scopes, and fixed Top-10 scores.

    Every gold record requires a retrieved list. Historical callers may supply
    lists longer than ten. Their ranks are preserved and scores are cut at ten.
    """
    ranked, summaries = _evaluate_retrieval(
        gold_records, predictions, TOP_K_VALUES, retrieval_depth=None,
    )
    ranked = ranked.drop(columns=["retrieval_observed", "source_hit", "retrieved_count"])
    legacy_fields = ["scope", "num_samples"]
    for cutoff in TOP_K_VALUES:
        legacy_fields.extend((f"hits@{cutoff}", f"hit@{cutoff}"))
    legacy_fields.append("mrr@10")
    return ranked, [{field: summary[field] for field in legacy_fields} for summary in summaries]


def evaluate_retrieval_observations(
    gold_records: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    retrieval_depth: int,
    cutoffs: Sequence[int],
) -> tuple[pd.DataFrame, list[dict]]:
    """Score an explicitly budgeted single retrieval ranking per observed ID.

    Gold supplies record_id, verdict, and nullable source_document_id.
    Observations supply record_id and ordered, unique retrieved_ids. A missing
    row is unobserved, while a row with [] records completed empty retrieval.
    Short lists are allowed. Both requested cutoffs and returned lengths must
    fit retrieval_depth. source_hit covers the complete observed ranking and
    is null when retrieval is unobserved. reciprocal_rank uses the largest
    requested cutoff, with null for unobserved rows.

    Each scope retains its planned count and unobserved count. num_samples is
    the observed denominator for Hit@K, MRR@K and mean returned documents.
    Available-source scopes also require a known gold source. Rates for a
    scope with no observations are None.
    """
    if not _positive_integer(retrieval_depth):
        raise ValueError("retrieval_depth must be a positive integer")
    if (
        not isinstance(cutoffs, Sequence) or isinstance(cutoffs, (str, bytes, bytearray))
        or not cutoffs or not all(map(_positive_integer, cutoffs))
    ):
        raise ValueError("cutoffs must be a nonempty sequence of positive integers")
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("Duplicate retrieval cutoffs")
    if max(cutoffs) > retrieval_depth:
        raise ValueError("A cutoff exceeds the recorded retrieval depth")
    return _evaluate_retrieval(
        gold_records, observations, tuple(int(cutoff) for cutoff in cutoffs),
        retrieval_depth=retrieval_depth,
    )


def _positive_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def _evaluate_retrieval(
    gold_records: pd.DataFrame,
    predictions: pd.DataFrame,
    cutoffs: tuple[int, ...],
    *,
    retrieval_depth: int | None,
) -> tuple[pd.DataFrame, list[dict]]:
    gold_records = require_columns(gold_records, ("record_id", "verdict", "source_document_id"))
    predictions = require_columns(predictions, ("record_id", "retrieved_ids"))
    ranked, observed = align_records(
        gold_records, predictions[["record_id", "retrieved_ids"]],
        require_complete=retrieval_depth is None,
    )
    if not ranked["verdict"].isin(LABEL_ORDER).all():
        raise ValueError("Invalid gold labels")
    available_sources = source_availability(ranked["source_document_id"])

    ranks = []
    lengths = []
    for source, ids, was_observed in zip(
        ranked["source_document_id"], ranked["retrieved_ids"], observed, strict=True,
    ):
        if not was_observed:
            ranks.append(None)
            lengths.append(None)
            continue
        validate_retrieved_ids(ids)
        if retrieval_depth is not None and len(ids) > retrieval_depth:
            raise ValueError("Returned documents exceed the recorded retrieval depth")
        ranks.append(find_source_rank(source, ids))
        lengths.append(len(ids))

    ranked["source_rank"] = pd.array(ranks, dtype="Int64")
    ranked["source_available"] = available_sources
    ranked["retrieval_observed"] = observed
    ranked["source_hit"] = ranked["source_rank"].notna().astype("boolean").where(observed)
    ranked["retrieved_count"] = pd.array(lengths, dtype="Int64")
    ranked["reciprocal_rank"] = _reciprocal_ranks(ranked["source_rank"], max(cutoffs)).where(observed)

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
        observed_rows = frame.loc[frame["retrieval_observed"]]
        count = len(observed_rows)
        summary = {
            "scope": scope,
            "planned": len(frame),
            "num_samples": count,
            "retrieval_unobserved": len(frame) - count,
            "mean_retrieved_documents": float(observed_rows["retrieved_count"].mean()) if count else None,
        }
        for cutoff in cutoffs:
            hits = int(observed_rows["source_rank"].le(cutoff).sum())
            summary[f"hits@{cutoff}"] = hits
            summary[f"hit@{cutoff}"] = hits / count if count else None
            summary[f"mrr@{cutoff}"] = (
                float(_reciprocal_ranks(observed_rows["source_rank"], cutoff).mean()) if count else None
            )
        summaries.append(summary)
    return ranked, summaries


def _reciprocal_ranks(ranks: pd.Series, cutoff: int) -> pd.Series:
    return ranks.where(ranks.le(cutoff)).rdiv(1.0).fillna(0.0).astype(float)
