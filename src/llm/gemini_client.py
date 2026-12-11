"""Lazy Gemini Developer API client with the historical smoke-test settings."""

import os
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

from pydantic import BaseModel

from .base import InferenceResult, LLMClient


@dataclass(frozen=True)
class GeminiConfig:
    model: str = "gemini-3.5-flash-lite"
    temperature: float = 1.0
    thinking_level: str = "minimal"
    max_output_tokens: int = 1024
    grounding: bool = False
    timeout_ms: int = 60000
    max_attempts: int = 1


def _enum_name(value: Any) -> str | None:
    return str(getattr(value, "value", value)).split(".")[-1] if value is not None else None


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, config: GeminiConfig | None = None, *, client: Any = None):
        self.config = config or GeminiConfig()
        if self.config.grounding:
            raise ValueError("Grounding is disabled for this research baseline")
        self._client = client

    def configuration(self) -> dict:
        return {"provider": self.provider, **asdict(self.config)}

    def _generate(
        self, user_prompt: str, system_prompt: str, schema: type[BaseModel] | None
    ) -> InferenceResult:
        result = InferenceResult(
            provider=self.provider, requested_model=self.config.model, status="error",
        )
        started = perf_counter()
        try:
            from google import genai
            from google.genai import types

            if self._client is None:
                key = os.environ.get("GEMINI_API_KEY")
                if not key:
                    result.error_type = "MissingAPIKey"
                    return result
                self._client = genai.Client(
                    api_key=key, vertexai=False,
                    http_options=types.HttpOptions(
                        timeout=self.config.timeout_ms,
                        retry_options=types.HttpRetryOptions(attempts=self.config.max_attempts),
                    ),
                )
            config = {
                "system_instruction": system_prompt,
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_output_tokens,
                "thinking_config": types.ThinkingConfig(
                    thinking_level=self.config.thinking_level, include_thoughts=False,
                ),
            }
            if schema is not None:
                config.update(
                    response_mime_type="application/json",
                    response_json_schema=schema.model_json_schema(),
                )
            started = perf_counter()
            response = self._client.models.generate_content(
                model=self.config.model, contents=user_prompt,
                config=types.GenerateContentConfig(**config),
            )
            result.latency_seconds = perf_counter() - started
            result.actual_model = getattr(response, "model_version", None)
            usage = getattr(response, "usage_metadata", None)
            for target, field in (
                ("input_tokens", "prompt_token_count"),
                ("output_tokens", "candidates_token_count"),
                ("thinking_tokens", "thoughts_token_count"),
                ("total_tokens", "total_token_count"),
            ):
                setattr(result, target, getattr(usage, field, None))
            candidates = getattr(response, "candidates", None) or []
            result.finish_reason = _enum_name(
                getattr(candidates[0], "finish_reason", None) if candidates else None
            )
            try:
                result.raw_response = response.text or ""
            except ValueError:
                result.raw_response = ""
            if result.finish_reason and result.finish_reason != "STOP":
                result.status = "incomplete"
                result.error_type = "IncompleteGeneration"
                result.error_code = result.finish_reason
            elif not result.raw_response.strip():
                result.status = "empty_response"
                result.error_type = "EmptyResponse"
                feedback = getattr(response, "prompt_feedback", None)
                result.error_code = _enum_name(getattr(feedback, "block_reason", None))
            else:
                result.status = "ok"
        except Exception as exc:  # noqa: BLE001 -- sanitize provider/transport failures
            result.latency_seconds = perf_counter() - started
            code = getattr(exc, "code", None)
            result.error_code = code if isinstance(code, int) else None
            if code == 429:
                result.error_type = "RateLimitError"
            elif isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
                result.error_type = "TimeoutError"
            else:
                result.error_type = type(exc).__name__
            # Exception messages/SDK request objects may contain credentials.
            result.status = "error"
        return result

    def close(self) -> None:
        """Release an SDK connection if one was created."""
        if self._client is not None:
            self._client.close()
            self._client = None
