"""Small synchronous inference contract shared by the research clients."""

from abc import ABC, abstractmethod
from collections.abc import Collection
from dataclasses import asdict, dataclass, replace
from typing import Literal

from pydantic import BaseModel, ValidationError

from .schemas import EvidenceValidationError, validate_structured_output

type InferenceStatus = Literal[
    "ok", "error", "invalid_output", "empty_response", "incomplete"
]


@dataclass
class InferenceResult:
    provider: str
    requested_model: str
    status: InferenceStatus
    actual_model: str | None = None
    model_revision: str | None = None
    # Generated text only, never SDK request objects, headers or exception messages.
    raw_response: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None
    latency_seconds: float | None = None
    finish_reason: str | None = None
    error_type: str | None = None
    error_code: int | str | None = None
    parsed: BaseModel | None = None

    def to_dict(self) -> dict:
        result = asdict(self)
        result["parsed"] = self.parsed.model_dump(mode="json") if self.parsed else None
        return result


class LLMClient(ABC):
    provider: str

    @abstractmethod
    def configuration(self) -> dict:
        """Return generation settings only; never include credentials."""

    @abstractmethod
    def _generate(
        self, user_prompt: str, system_prompt: str, schema: type[BaseModel] | None
    ) -> InferenceResult:
        """Provider implementation; importing a client never invokes this."""

    def generate_text(
        self, user_prompt: str, system_prompt: str = "Bạn là một trợ lý AI."
    ) -> InferenceResult:
        return self._generate(user_prompt, system_prompt, None)

    def generate_structured[T: BaseModel](
        self,
        user_prompt: str,
        schema: type[T],
        *,
        system_prompt: str = "Bạn là một trợ lý AI.",
        allowed_evidence_ids: Collection[str] | None = None,
    ) -> InferenceResult:
        result = self._generate(user_prompt, system_prompt, schema)
        if result.status != "ok":
            return result
        if not result.raw_response or not result.raw_response.strip():
            return replace(result, status="empty_response", error_type="EmptyResponse")
        try:
            parsed = validate_structured_output(
                result.raw_response, schema, allowed_evidence_ids
            )
        except ValidationError as exc:
            invalid_json = any(error["type"] == "json_invalid" for error in exc.errors())
            return replace(
                result, status="invalid_output", error_type="ValidationError",
                error_code="invalid_json" if invalid_json else "schema_validation",
            )
        except EvidenceValidationError as exc:
            return replace(
                result, status="invalid_output", error_type="EvidenceValidationError",
                error_code=str(exc),
            )
        return replace(result, parsed=parsed)
