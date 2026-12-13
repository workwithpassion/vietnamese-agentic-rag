"""Explicit, reusable CUDA/BF16 Qwen3 loading; GPU libraries are optional."""

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

from pydantic import BaseModel

from .base import InferenceResult, LLMClient


@dataclass(frozen=True)
class QwenConfig:
    model: str = "Qwen/Qwen3-8B"
    revision: str = "b968826d9c46dd6066d109eabc6255188de91218"
    dtype: str = "bfloat16"
    device: str = "cuda:0"
    enable_thinking: bool = False
    seed: int = 42
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    max_new_tokens: int = 512


class QwenClient(LLMClient):
    provider = "qwen"

    def __init__(
        self, config: QwenConfig | None = None, *,
        model: Any = None, tokenizer: Any = None, torch_module: Any = None,
    ):
        self.config = config or QwenConfig()
        if self.config.dtype != "bfloat16" or self.config.enable_thinking:
            raise ValueError("This client requires BF16 and thinking disabled")
        if not self.config.device.startswith("cuda"):
            raise ValueError("This client requires CUDA")
        supplied = [model is not None, tokenizer is not None, torch_module is not None]
        if any(supplied) and not all(supplied):
            raise ValueError("Inject model, tokenizer and torch_module together")
        self._model, self._tokenizer, self._torch = model, tokenizer, torch_module
        self._revision = None  # Injected test doubles do not prove a model revision.

    def configuration(self) -> dict:
        return {"provider": self.provider, **asdict(self.config)}

    def load(self) -> "QwenClient":
        """May download weights: call explicitly in the verified Molab GPU runtime."""
        if self._model is not None:
            return self
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA with BF16 support is required; no dtype fallback")
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model, revision=self.config.revision,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model, revision=self.config.revision, torch_dtype=torch.bfloat16,
        ).to(self.config.device)
        model.eval()
        torch.cuda.synchronize()
        self._model, self._tokenizer, self._torch = model, tokenizer, torch
        self._revision = self.config.revision
        return self

    def _generate(
        self, user_prompt: str, system_prompt: str, schema: type[BaseModel] | None
    ) -> InferenceResult:
        result = InferenceResult(
            provider=self.provider, requested_model=self.config.model, status="error",
            actual_model=self.config.model if self._revision else None,
            model_revision=self._revision,
        )
        if self._model is None:
            result.error_type = "ModelNotLoaded"
            return result
        started = None
        try:
            # Structured Qwen output is prompted JSON, validated by the shared base.
            text = self._tokenizer.apply_chat_template(
                [{"role": "system", "content": system_prompt},
                 {"role": "user", "content": user_prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=self.config.enable_thinking,
            )
            inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
            result.input_tokens = inputs["input_ids"].shape[-1]
            self._torch.manual_seed(self.config.seed)
            self._torch.cuda.synchronize()
            started = perf_counter()
            with self._torch.inference_mode():
                generated = self._model.generate(
                    **inputs, max_new_tokens=self.config.max_new_tokens,
                    do_sample=self.config.do_sample, temperature=self.config.temperature,
                    top_p=self.config.top_p, top_k=self.config.top_k, min_p=self.config.min_p,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            self._torch.cuda.synchronize()
            result.latency_seconds = perf_counter() - started
            output_ids = generated[0, result.input_tokens:]
            result.output_tokens = len(output_ids)
            result.total_tokens = result.input_tokens + result.output_tokens
            result.raw_response = self._tokenizer.decode(
                output_ids, skip_special_tokens=True,
            ).strip()
            eos_ids = getattr(self._model.generation_config, "eos_token_id", None)
            if eos_ids is None:
                eos_ids = self._tokenizer.eos_token_id
            eos_ids = eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids]
            ended = bool(len(output_ids) and int(output_ids[-1]) in eos_ids)
            if ended:
                result.finish_reason = "eos"
            elif result.output_tokens >= self.config.max_new_tokens:
                result.status = "incomplete"
                result.finish_reason = "length"
                result.error_type = "IncompleteGeneration"
                return result
            result.status = "ok" if result.raw_response else "empty_response"
            result.error_type = None if result.raw_response else "EmptyResponse"
        except Exception as exc:  # noqa: BLE001 -- sanitize GPU/runtime failures
            if started is not None and result.latency_seconds is None:
                result.latency_seconds = perf_counter() - started
            result.status = "error"
            result.error_type = type(exc).__name__  # Never persist exception messages.
        return result
