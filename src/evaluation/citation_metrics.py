"""Audit citation ID contracts for selected evidence-based predictions."""

import pandas as pd
from pydantic import ValidationError

from llm.schemas import (
    EvidenceValidationError,
    VerificationResult,
    validate_evidence_ids,
)

from ._retrieval_inputs import (
    align_records,
    require_columns,
    source_availability,
    validate_retrieved_ids,
)


def evaluate_citations(
    gold_records: pd.DataFrame, selected: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Audit normalized candidates using the schema and evidence context.

    Gold supplies record_id and nullable source_document_id. Selected rows
    supply record_id, status, parsed (a schema payload), and retrieved_ids.
    Absent rows and non-ok statuses are unassessed. For ok candidates, schema
    failures are recorded separately and only schema-valid rows enter the ID
    contract denominator. A schema-valid candidate must supply its ordered
    retrieval context, including an empty list for completed empty retrieval.

    total_cited_ids counts raw list entries across checked predictions. The
    mean uses distinct IDs per contract-valid prediction, including valid NEI.
    Source hit rate uses contract-valid SUPPORTED/REFUTED predictions with a
    known source. Empty denominators produce None. Results describe the
    supplied selection. An ID match cannot establish semantic grounding,
    faithfulness, evidence sufficiency, citation precision or citation recall.
    """
    gold = require_columns(gold_records, ("record_id", "source_document_id"))
    columns = ("record_id", "status", "parsed", "retrieved_ids")
    selected = require_columns(selected, columns)
    if not all(isinstance(status, str) and status.strip() for status in selected["status"]):
        raise ValueError("Invalid prediction status")

    aligned, observed = align_records(
        gold[["record_id", "source_document_id"]], selected[list(columns)]
    )
    aligned["prediction_observed"] = observed
    aligned["source_available"] = source_availability(aligned["source_document_id"])

    audits = [_audit_prediction(row) for row in aligned.itertuples(index=False)]
    fields = (
        "structured_output_valid", "citation_contract_valid", "validation_error",
        "predicted_verdict", "cited_ids", "explanation", "raw_cited_count",
        "distinct_cited_count", "source_cited",
    )
    audited = pd.DataFrame(audits, columns=fields, index=aligned.index)
    for column in ("structured_output_valid", "citation_contract_valid", "source_cited"):
        audited[column] = audited[column].astype("boolean")
    for column in ("raw_cited_count", "distinct_cited_count"):
        audited[column] = audited[column].astype("Int64")
    aligned = pd.concat([aligned.drop(columns="parsed"), audited], axis=1)

    checked = int(aligned["citation_contract_valid"].notna().sum())
    valid = aligned["citation_contract_valid"].fillna(False)
    valid_count = int(valid.sum())
    eligible = valid & aligned["source_available"] & aligned["predicted_verdict"].isin(("SUPPORTED", "REFUTED"))
    aligned["source_citation_eligible"] = eligible
    eligible_count = int(eligible.sum())
    source_cited_count = int(aligned.loc[eligible, "source_cited"].sum())
    return aligned, {
        "checked_predictions": checked,
        "citation_valid_count": valid_count,
        "citation_invalid_count": checked - valid_count,
        "citation_valid_rate": valid_count / checked if checked else None,
        "total_cited_ids": int(aligned["raw_cited_count"].sum()),
        "eligible_source_citation_predictions": eligible_count,
        "source_cited_count": source_cited_count,
        "source_citation_hit_rate": source_cited_count / eligible_count if eligible_count else None,
        "mean_cited_documents_valid": (
            float(aligned.loc[valid, "distinct_cited_count"].mean()) if valid_count else None
        ),
    }


def _audit_prediction(row) -> dict:
    if not row.prediction_observed or row.status != "ok":
        return {}
    try:
        parsed = VerificationResult.model_validate(row.parsed, strict=True)
    except ValidationError:
        return {"structured_output_valid": False, "validation_error": "invalid_structured_output"}

    validate_retrieved_ids(row.retrieved_ids)
    error = None
    try:
        validate_evidence_ids(parsed, row.retrieved_ids)
    except EvidenceValidationError as exc:
        error = str(exc)
    return {
        "structured_output_valid": True,
        "citation_contract_valid": error is None,
        "validation_error": error,
        "predicted_verdict": parsed.verdict,
        "cited_ids": parsed.evidence_ids,
        "explanation": parsed.explanation,
        "raw_cited_count": len(parsed.evidence_ids),
        "distinct_cited_count": len(set(parsed.evidence_ids)),
        "source_cited": row.source_document_id in parsed.evidence_ids if row.source_available else None,
    }
