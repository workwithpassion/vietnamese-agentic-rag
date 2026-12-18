"""Offline contract tests. SDK responses and GPU objects are injected test doubles."""

import json
import socket
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from llm import (
    DirectVerificationResult,
    GeminiClient,
    GeminiConfig,
    QwenClient,
    QwenConfig,
    VerificationResult,
)
from scripts import smoke_test_llm as smoke
from verification.direct_llm import (
    B1_PROMPT_VERSION,
    B1_SYSTEM_PROMPT,
    build_direct_prompt,
    predict_direct,
    prompt_fingerprint,
    prompt_metadata,
)
from verification.matched_protocol import (
    PROTOCOL_PATH,
    configured_client,
    load_protocol,
)
from verification.naive_rag import predict_naive_rag

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Live network/SDK construction is forbidden in offline tests")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(genai, "Client", forbidden)


def prediction(verdict="SUPPORTED", ids=None):
    return json.dumps({
        "verdict": verdict, "explanation": "Giải thích thử nghiệm.",
        "evidence_ids": (["E1"] if verdict != "NEI" else []) if ids is None else ids,
    }, ensure_ascii=False)


def sdk_response(text, *, finish="STOP", usage=None, model="gemini-observed-version"):
    return types.GenerateContentResponse(
        model_version=model, usage_metadata=usage,
        candidates=[types.Candidate(
            finish_reason=finish,
            content=types.Content(parts=[types.Part(text=text)]),
        )],
    )


class FakeSDK:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.models = SimpleNamespace(generate_content=self.generate_content)
        self.closed = False

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response

    def close(self):
        self.closed = True


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 99

    def __init__(self, text):
        self.text = text
        self.template_kwargs = None
        self.decoded_ids = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = kwargs
        return "formatted prompt"

    def __call__(self, text, **kwargs):
        return FakeInputs(input_ids=np.array([[100, 101, 102]]))

    def decode(self, ids, **kwargs):
        self.decoded_ids = list(ids)
        return self.text


class FakeModel:
    device = "cuda:0"
    generation_config = SimpleNamespace(eos_token_id=99)

    def __init__(self, completion=None):
        self.completion = [10, 11, 99] if completion is None else completion
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return np.array([[100, 101, 102, *self.completion]])

    def to(self, device):
        assert device == "cuda:0"
        return self

    def eval(self):
        return self


def fake_torch():
    return SimpleNamespace(
        manual_seed=Mock(), inference_mode=nullcontext, bfloat16="fake-bfloat16",
        cuda=SimpleNamespace(
            synchronize=Mock(), is_available=lambda: True, is_bf16_supported=lambda: True,
        ),
    )


def client_for(provider, raw):
    if provider == "gemini":
        return GeminiClient(client=FakeSDK([sdk_response(raw)]))
    return QwenClient(model=FakeModel(), tokenizer=FakeTokenizer(raw), torch_module=fake_torch())


@pytest.mark.parametrize("provider", ["gemini", "qwen"])
@pytest.mark.parametrize("verdict", ["SUPPORTED", "REFUTED", "NEI"])
def test_valid_structured(provider, verdict):
    result = client_for(provider, prediction(verdict)).generate_structured(
        "Phát biểu", VerificationResult, allowed_evidence_ids={"E1"},
    )
    assert result.status == "ok"
    assert result.parsed.verdict == verdict
    assert result.to_dict()["parsed"]["evidence_ids"] == ([] if verdict == "NEI" else ["E1"])


@pytest.mark.parametrize("provider", ["gemini", "qwen"])
@pytest.mark.parametrize("raw, code", [
    ("not JSON", "invalid_json"),
    ("```json\n{}\n```", "invalid_json"),
    (prediction("MAYBE"), "schema_validation"),
    (prediction(ids=["E999"]), "unknown_evidence_ids"),
    (prediction(ids=[]), "missing_evidence_ids"),
    (prediction("REFUTED", []), "missing_evidence_ids"),
    (prediction("NEI", ["E1"]), "nei_requires_empty_evidence_ids"),
    ('{"verdict":"NEI","explanation":5,"evidence_ids":[]}', "schema_validation"),
    ('{"verdict":"NEI","explanation":"x"}', "schema_validation"),
])
def test_invalid_output_keeps_raw_and_never_becomes_nei(provider, raw, code):
    result = client_for(provider, raw).generate_structured(
        "claim", VerificationResult, allowed_evidence_ids={"E1"},
    )
    assert result.status == "invalid_output"
    assert result.error_code == code
    assert result.raw_response == raw
    assert result.parsed is None


def test_verification_requires_evidence_context():
    result = client_for("gemini", prediction()).generate_structured("x", VerificationResult)
    assert result.error_code == "evidence_context_required"


def test_generic_schema_and_text_generation():
    class Answer(BaseModel):
        answer: str

    client = GeminiClient(client=FakeSDK([
        sdk_response('{"answer":"hello"}'), sdk_response("xin chào"),
    ]))
    result = client.generate_structured("x", Answer)
    assert result.parsed.answer == "hello"
    assert client.generate_text("x").raw_response == "xin chào"


def test_gemini_native_schema_and_normalization():
    sdk = FakeSDK([sdk_response(prediction(), usage=types.GenerateContentResponseUsageMetadata(
        prompt_token_count=12, candidates_token_count=20,
        thoughts_token_count=4, total_token_count=36,
    ))])
    result = GeminiClient(client=sdk).generate_structured(
        "claim", VerificationResult, system_prompt="system", allowed_evidence_ids={"E1"},
    )
    assert result.provider == "gemini"
    assert result.requested_model == "gemini-3.5-flash-lite"
    assert result.actual_model == "gemini-observed-version"
    assert result.model_revision is None
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (12, 20, 4)
    assert result.total_tokens == 36
    assert result.finish_reason == "STOP"
    assert result.latency_seconds >= 0
    assert sdk.calls[0]["model"] == "gemini-3.5-flash-lite"
    config = sdk.calls[0]["config"]
    assert config.response_json_schema == VerificationResult.model_json_schema()
    assert config.response_mime_type == "application/json"
    assert config.max_output_tokens == 1024
    assert {"temperature", "top_p", "top_k", "seed"}.isdisjoint(config.model_dump(exclude_unset=True))
    assert config.thinking_config.thinking_level.value.lower() == "minimal"
    assert config.thinking_config.include_thoughts is False
    assert config.tools is None  # No search grounding.


def test_missing_provider_measurements_remain_none():
    result = GeminiClient(client=FakeSDK([sdk_response("ok", model=None)])).generate_text("x")
    assert result.status == "ok"
    for field in ("actual_model", "input_tokens", "output_tokens", "thinking_tokens", "total_tokens"):
        assert getattr(result, field) is None


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_response(text):
    result = GeminiClient(client=FakeSDK([sdk_response(text)])).generate_structured(
        "x", VerificationResult, allowed_evidence_ids={"E1"},
    )
    assert result.status == "empty_response" and result.parsed is None


def test_missing_candidates_and_prompt_block():
    response = types.GenerateContentResponse(
        candidates=[], prompt_feedback=types.GenerateContentResponsePromptFeedback(
            block_reason="SAFETY",
        ),
    )
    result = GeminiClient(client=FakeSDK([response])).generate_text("x")
    assert result.status == "empty_response"
    assert result.error_code == "SAFETY"


@pytest.mark.parametrize("reason", ["MAX_TOKENS", "SAFETY"])
def test_incomplete_response_is_not_a_prediction(reason):
    raw = prediction("NEI")
    result = GeminiClient(client=FakeSDK([sdk_response(raw, finish=reason)])).generate_structured(
        "x", VerificationResult, allowed_evidence_ids={"E1"},
    )
    assert result.status == "incomplete" and result.parsed is None
    assert result.raw_response == raw and result.error_code == reason


@pytest.mark.parametrize("error, expected_type, code", [
    (errors.ClientError(429, {"error": {"message": "fake-secret-marker"}}), "RateLimitError", 429),
    (errors.ServerError(503, {"error": {"message": "fake-secret-marker"}}), "ServerError", 503),
    (TimeoutError("fake-secret-marker"), "TimeoutError", None),
    (RuntimeError("fake-secret-marker"), "RuntimeError", None),
])
def test_api_errors_are_sanitized_without_retry(error, expected_type, code):
    sdk = FakeSDK([error])
    result = GeminiClient(client=sdk).generate_structured(
        "x", VerificationResult, allowed_evidence_ids={"E1"},
    )
    assert result.status == "error" and result.parsed is None
    assert result.error_type == expected_type and result.error_code == code
    assert result.raw_response is None and result.input_tokens is None
    assert "fake-secret-marker" not in json.dumps(result.to_dict())
    assert len(sdk.calls) == 1


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = GeminiClient().generate_text("x")
    assert result.error_type == "MissingAPIKey"


def test_lazy_sdk_creation_timeout_and_reuse(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    sdk = FakeSDK([sdk_response("first"), sdk_response("second")])
    factory = Mock(return_value=sdk)
    monkeypatch.setattr(genai, "Client", factory)
    client = GeminiClient()
    factory.assert_not_called()
    assert client.generate_text("x").status == "ok"
    assert client.generate_text("x").status == "ok"
    factory.assert_called_once()
    options = factory.call_args.kwargs["http_options"]
    assert options.timeout == 60000 and options.retry_options.attempts == 1
    assert factory.call_args.kwargs["vertexai"] is False
    assert "fake-test-key" not in json.dumps(client.configuration())
    client.close()
    assert sdk.closed


def test_qwen_completion_only_usage_and_generation_settings():
    tokenizer, model, torch = FakeTokenizer(prediction()), FakeModel(), fake_torch()
    client = QwenClient(model=model, tokenizer=tokenizer, torch_module=torch)
    result = client.generate_text("x")
    assert result.status == "ok" and result.raw_response == prediction()
    assert tokenizer.decoded_ids == [10, 11, 99]  # Prompt tokens were not decoded.
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (3, 3, 6)
    assert result.thinking_tokens is None and result.finish_reason == "eos"
    assert result.model_revision is None  # Test doubles are not real model provenance.
    assert tokenizer.template_kwargs["enable_thinking"] is False
    torch.manual_seed.assert_called_once_with(42)
    assert torch.cuda.synchronize.call_count == 2
    for name, value in {"max_new_tokens": 512, "temperature": 0.7,
                        "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                        "do_sample": True, "pad_token_id": 99}.items():
        assert model.generate_kwargs[name] == value


def test_qwen_needs_explicit_load():
    assert QwenClient().generate_text("x").error_type == "ModelNotLoaded"


def test_qwen_load_once_with_pinned_revision(monkeypatch):
    torch = fake_torch()
    model_factory = Mock(return_value=FakeModel())
    tokenizer_factory = Mock(return_value=FakeTokenizer("ok"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_factory),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=model_factory),
    ))
    client = QwenClient().load()
    client.load()
    model_factory.assert_called_once()
    tokenizer_factory.assert_called_once()
    assert model_factory.call_args.kwargs["revision"] == QwenConfig().revision
    assert model_factory.call_args.kwargs["torch_dtype"] == torch.bfloat16
    assert tokenizer_factory.call_args.kwargs["revision"] == QwenConfig().revision
    assert model_factory.call_args.args == tokenizer_factory.call_args.args == ("Qwen/Qwen3-8B",)
    assert client.generate_text("x").model_revision == QwenConfig().revision


def test_qwen_refuses_dtype_fallback(monkeypatch):
    torch = fake_torch()
    torch.cuda.is_bf16_supported = lambda: False
    factory = Mock(side_effect=AssertionError("Must not download"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=factory),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=factory),
    ))
    with pytest.raises(RuntimeError, match="BF16"):
        QwenClient().load()
    factory.assert_not_called()


def test_qwen_token_limit_and_empty_response():
    client = QwenClient(
        model=FakeModel([10] * 512), tokenizer=FakeTokenizer(prediction("NEI")),
        torch_module=fake_torch(),
    )
    result = client.generate_structured("x", VerificationResult, allowed_evidence_ids={"E1"})
    assert result.status == "incomplete" and result.parsed is None
    assert result.finish_reason == "length"
    assert client_for("qwen", "").generate_text("x").status == "empty_response"


def test_qwen_failure():
    model = FakeModel()
    model.generate = Mock(side_effect=RuntimeError("fake-secret-marker"))
    result = QwenClient(
        model=model, tokenizer=FakeTokenizer("x"), torch_module=fake_torch(),
    ).generate_text("x")
    assert result.status == "error" and result.error_type == "RuntimeError"
    assert result.output_tokens is None
    assert "fake-secret-marker" not in json.dumps(result.to_dict())


def test_imports_do_not_load_gpu_libraries_or_make_requests():
    code = """
import builtins
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'google'}:
        raise AssertionError('Import must remain lazy')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded
import llm
llm.QwenClient()
llm.GeminiClient()
"""
    # sys.path is set explicitly so an uploaded source tree is tested too.
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r})\n" + code],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("provider", ["gemini", "qwen"])
def test_original_cases_prompts_and_configuration(provider):
    filename = "qwen3_8b_smoke_test.json" if provider == "qwen" else "gemini_smoke_test.json"
    historical = json.loads((ROOT / "experiments/results/setup" / filename).read_text("utf-8"))
    assert smoke.VERIFICATION_PROMPTS[provider] == historical["verification_prompt"]
    assert smoke.SMOKE_CASES == [
        {field: row[field] for field in ("id", "claim", "evidence", "expected")}
        for row in historical["smoke_tests"]
    ]
    config = QwenClient().configuration() if provider == "qwen" else GeminiClient().configuration()
    for field, value in historical["generation_config"].items():
        if field not in ("provider", "max_new_tokens" if provider == "qwen" else "temperature"):
            assert config[field] == value
    if provider == "qwen":
        assert config["revision"] == historical["model"]["revision"]
        assert config["dtype"] == "bfloat16" and config["device"] == "cuda:0"
        assert config["max_new_tokens"] == 512 and config["do_sample"] is True
    else:
        assert {"temperature", "top_p", "top_k", "seed"}.isdisjoint(config)


@pytest.mark.parametrize("verdict", ["SUPPORTED", "REFUTED", "NEI"])
def test_direct_valid_only_needs_verdict_and_explanation(verdict):
    raw = json.dumps({"verdict": verdict, "explanation": "Giải thích."})
    sdk = FakeSDK([sdk_response(raw)])
    claim = 'Phát biểu có "dấu ngoặc kép".'
    result = predict_direct(GeminiClient(client=sdk), claim)
    assert isinstance(result.parsed, DirectVerificationResult)
    assert result.parsed.verdict == verdict
    assert set(result.parsed.model_dump()) == {"verdict", "explanation"}
    assert sdk.calls[0]["contents"] == build_direct_prompt(claim)
    assert json.loads(sdk.calls[0]["contents"].split("\n", 1)[1]) == claim
    config = sdk.calls[0]["config"]
    assert config.system_instruction == B1_SYSTEM_PROMPT
    assert config.response_json_schema == DirectVerificationResult.model_json_schema()


@pytest.mark.parametrize("response, status", [
    (sdk_response('{"verdict":"UNKNOWN","explanation":"Kiểm thử."}'), "invalid_output"),
    (sdk_response('{"verdict":"NEI"}'), "invalid_output"),
    (sdk_response('{"verdict":"NEI","explanation":"Thiếu "dữ liệu"."}'), "invalid_output"),
    (sdk_response('{"verdict":"NEI","explanation":"Thiếu dữ liệu."}', finish="MAX_TOKENS"), "incomplete"),
    (sdk_response(""), "empty_response"),
    (errors.ClientError(429, {"error": {"message": "quota"}}), "error"),
])
def test_direct_invalid_or_failed_response_does_not_become_nei(response, status):
    result = predict_direct(GeminiClient(client=FakeSDK([response])), "Một phát biểu.")
    assert result.status == status
    assert result.parsed is None


def test_direct_preserves_validated_prompt_hash():
    assert B1_PROMPT_VERSION == "b1_zero_shot_v1"
    expected = "6a5765d4a6b327f31c560d2ff0d1a35d93395e59aabc816030e97248d51cf933"
    assert prompt_fingerprint() == expected
    for name in (
        "gemini/b1_gemini_dev_20261213T073956860076Z.json",
        "qwen/b1_qwen_dev_20261213T085335345309Z.json",
    ):
        report = json.loads((ROOT / "experiments/results/b1" / name).read_text("utf-8"))
        assert prompt_metadata() == report["prompt"]
        assert report["prompt_sha256"] == expected


def test_shared_smoke_report_and_exclusive_save(workspace_tmp_path):
    sdk = FakeSDK([sdk_response(prediction(case["expected"])) for case in smoke.SMOKE_CASES])
    report = smoke.run_smoke_test(GeminiClient(client=sdk), source_sha="a" * 40)
    assert report["summary"]["all_passed"] is True
    assert report["source"]["origin"] == "manual (unverified)"
    assert all(row["validation_status"] == "PASS" for row in report["smoke_tests"])
    assert report["smoke_tests"][2]["evidence_ids"] == []
    target = workspace_tmp_path / "integration.json"
    smoke.save_report(report, target)
    assert json.loads(target.read_text("utf-8")) == report
    with pytest.raises(FileExistsError):
        smoke.save_report(report, target)


def test_shared_smoke_api_failure_does_not_pass_or_predict_nei():
    sdk = FakeSDK([TimeoutError("safe fake")])
    report = smoke.run_smoke_test(GeminiClient(client=sdk))
    assert report["summary"]["all_passed"] is False
    assert report["summary"]["complete"] is False
    assert report["summary"]["executed_cases"] == 1
    assert report["smoke_tests"][0]["predicted"] is None


def test_cli_refuses_historical_output_before_inference():
    with pytest.raises(SystemExit) as exc:
        smoke.main(["--provider", "gemini", "--output",
                    str(ROOT / "experiments/results/setup/gemini_smoke_test.json")])
    assert exc.value.code == 2


@pytest.mark.parametrize("config", [
    replace(QwenConfig(), dtype="float16"), replace(QwenConfig(), enable_thinking=True),
    replace(QwenConfig(), device="cpu"),
])
def test_qwen_rejects_unverified_modes(config):
    with pytest.raises(ValueError):
        QwenClient(config)


def test_gemini_rejects_grounding():
    with pytest.raises(ValueError):
        GeminiClient(replace(GeminiConfig(), grounding=True))


@pytest.mark.parametrize("provider", ["Gemini", "Qwen"])
def test_frozen_client_forwards_runtime_settings_to_both_methods(provider, monkeypatch):
    protocol = load_protocol(ROOT / PROTOCOL_PATH)
    configured = configured_client(protocol, provider)
    b1 = json.dumps({"verdict": "SUPPORTED", "explanation": "ok"})
    b2 = prediction()
    retriever = SimpleNamespace(retrieve=Mock(return_value=[{"document_id": "E1", "text": "evidence"}]))
    if provider == "Gemini":
        sdk = FakeSDK([sdk_response(b1), sdk_response(b2)])
        factory = Mock(return_value=sdk)
        monkeypatch.setattr(genai, "Client", factory)
        monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
        client = configured
    else:
        tokenizer, model, torch = FakeTokenizer(b1), FakeModel(), fake_torch()
        tokenizer.decode = Mock(side_effect=[b1, b2])
        runtime = Mock()
        runtime.attach_mock(torch.manual_seed, "seed")
        model.generate = Mock(wraps=model.generate)
        runtime.attach_mock(model.generate, "generate")
        client = QwenClient(config=configured.config, model=model, tokenizer=tokenizer, torch_module=torch)

    assert client.configuration() == protocol["backbones"][provider]
    assert predict_direct(client, "claim").status == "ok"
    assert predict_naive_rag(client, retriever, "claim")[1].status == "ok"
    retriever.retrieve.assert_called_once_with(query="claim", top_k=5)
    if provider == "Gemini":
        factory.assert_called_once()
        assert [call["model"] for call in sdk.calls] == ["gemini-3.5-flash-lite"] * 2
        assert [call["config"].response_json_schema for call in sdk.calls] == [
            DirectVerificationResult.model_json_schema(), VerificationResult.model_json_schema(),
        ]
    else:
        assert [call[0] for call in runtime.mock_calls] == ["seed", "generate"] * 2
        assert [call.args for call in torch.manual_seed.call_args_list] == [(42,), (42,)]
