"""Shared structured output and evidence validation; no retrieval logic."""

from collections.abc import Collection
from typing import Literal

from pydantic import BaseModel


class VerificationResult(BaseModel):
    verdict: Literal["SUPPORTED", "REFUTED", "NEI"]
    explanation: str
    evidence_ids: list[str]


# Keep this schema independent of the evidence-based task.
class DirectVerificationResult(BaseModel):
    verdict: Literal["SUPPORTED", "REFUTED", "NEI"]
    explanation: str


class EvidenceValidationError(ValueError):
    """A schema-valid prediction violated the supplied evidence contract."""


def validate_evidence_ids(
    prediction: VerificationResult, allowed_evidence_ids: Collection[str]
) -> None:
    """Apply the rules used in both historical notebook smoke tests."""
    if not set(prediction.evidence_ids).issubset(allowed_evidence_ids):
        raise EvidenceValidationError("unknown_evidence_ids")
    if prediction.verdict == "NEI":
        if prediction.evidence_ids:
            raise EvidenceValidationError("nei_requires_empty_evidence_ids")
    elif not prediction.evidence_ids:
        raise EvidenceValidationError("missing_evidence_ids")


def validate_structured_output[T: BaseModel](
    raw: str, schema: type[T], allowed_evidence_ids: Collection[str] | None = None
) -> T:
    parsed = schema.model_validate_json(raw, strict=True)
    if isinstance(parsed, VerificationResult):
        if allowed_evidence_ids is None:
            raise EvidenceValidationError("evidence_context_required")
        validate_evidence_ids(parsed, allowed_evidence_ids)
    return parsed
