"""Offline checks for the B2 prompt and one-step verification pipeline."""

import json
from unittest.mock import Mock

import pytest

from llm import InferenceResult, LLMClient, VerificationResult
from verification.naive_rag import (
    B2_SYSTEM_PROMPT,
    build_prompt_inputs,
    predict_naive_rag,
    prompt_fingerprint,
)


class StubRetriever:
    def __init__(self, documents=(), error=None):
        self.retrieve = Mock(return_value=list(documents), side_effect=error)


class MockClient(LLMClient):
    provider = "mock"

    def __init__(self, raw_response=None, error_code=None):
        self.result = InferenceResult(
            provider=self.provider,
            requested_model="mock",
            status="ok" if error_code is None else "error",
            raw_response=raw_response,
            error_type="ServerError" if error_code is not None else None,
            error_code=error_code,
        )
        self.generate_structured = Mock(wraps=self.generate_structured)

    def configuration(self):
        return {"provider": self.provider}

    def _generate(self, user_prompt, system_prompt, schema):
        return self.result


@pytest.fixture
def ranked_documents():
    return [
        {"document_id": "S0050", "text": "Hà Nội là thủ đô.", "score": 8.0, "rank": 1},
        {"document_id": "S0002", "text": "Việt Nam ở Đông Nam Á.", "score": 2.0, "rank": 2},
    ]


def response(verdict, evidence_ids):
    return json.dumps({
        "verdict": verdict,
        "explanation": "Giải thích.",
        "evidence_ids": evidence_ids,
    })


def test_calls_retrieval_and_generation_once(ranked_documents):
    claim = "Hà Nội là thủ đô Việt Nam."
    retriever = StubRetriever(ranked_documents)
    client = MockClient(response("SUPPORTED", ["S0050"]))

    retrieved, result = predict_naive_rag(client, retriever, claim)

    retriever.retrieve.assert_called_once_with(query=claim, top_k=5)
    client.generate_structured.assert_called_once_with(
        user_prompt=build_prompt_inputs(claim, ranked_documents)[0],
        schema=VerificationResult,
        system_prompt=B2_SYSTEM_PROMPT,
        allowed_evidence_ids={"S0050", "S0002"},
    )
    assert retrieved == ranked_documents
    assert result.status == "ok"


def test_prompt_serialization_and_evidence_order(ranked_documents):
    prompt, allowed_ids = build_prompt_inputs("Hà Nội.", ranked_documents)

    assert prompt == """{
  "claim": "Hà Nội.",
  "evidence": [
    {
      "document_id": "S0050",
      "text": "Hà Nội là thủ đô."
    },
    {
      "document_id": "S0002",
      "text": "Việt Nam ở Đông Nam Á."
    }
  ]
}"""
    assert allowed_ids == {"S0050", "S0002"}


def test_inference_excludes_gold_metadata(ranked_documents):
    ranked_documents[0].update(
        record_id="dev:12", verdict="REFUTED", source_document_id="S0999"
    )
    retriever = StubRetriever(ranked_documents)
    client = MockClient(response("NEI", []))

    predict_naive_rag(client, retriever, "Một phát biểu.", top_k=2)

    retriever.retrieve.assert_called_once_with(query="Một phát biểu.", top_k=2)
    request = client.generate_structured.call_args.kwargs
    assert json.loads(request["user_prompt"]) == {
        "claim": "Một phát biểu.",
        "evidence": [
            {"document_id": "S0050", "text": "Hà Nội là thủ đô."},
            {"document_id": "S0002", "text": "Việt Nam ở Đông Nam Á."},
        ],
    }
    assert request["allowed_evidence_ids"] == {"S0050", "S0002"}


def test_historical_prompt_fingerprint():
    assert prompt_fingerprint() == (
        "3690fbba6230efd79aa98d1371ca96f638c3c0c138974b43f21b35f8b1b24330"
    )


@pytest.mark.parametrize(("verdict", "evidence_ids"), [
    ("SUPPORTED", ["S0050"]),
    ("REFUTED", ["S0002"]),
    ("NEI", []),
])
def test_valid_structured_verdicts(ranked_documents, verdict, evidence_ids):
    client = MockClient(response(verdict, evidence_ids))
    _, result = predict_naive_rag(client, StubRetriever(ranked_documents), "Phát biểu.")

    assert result.status == "ok"
    assert result.parsed.verdict == verdict
    assert result.parsed.evidence_ids == evidence_ids


def test_empty_retrieval_still_requests_a_verdict():
    client = MockClient(response("NEI", []))
    retrieved, result = predict_naive_rag(client, StubRetriever(), "Phát biểu.")

    assert retrieved == []
    assert result.status == "ok" and result.parsed.verdict == "NEI"
    client.generate_structured.assert_called_once()
    request = client.generate_structured.call_args.kwargs
    assert json.loads(request["user_prompt"]) == {"claim": "Phát biểu.", "evidence": []}
    assert request["allowed_evidence_ids"] == set()


@pytest.mark.parametrize(("raw_response", "error_code"), [
    (response("SUPPORTED", ["UNKNOWN"]), "unknown_evidence_ids"),
    (response("REFUTED", []), "missing_evidence_ids"),
    (response("NEI", ["S0050"]), "nei_requires_empty_evidence_ids"),
    ('{"verdict":"SUPPORTED","explanation":"Missing field."}', "schema_validation"),
    ('{bad json', "invalid_json"),
])
def test_invalid_outputs_preserve_validation_error(ranked_documents, raw_response, error_code):
    client = MockClient(raw_response)
    _, result = predict_naive_rag(client, StubRetriever(ranked_documents), "Phát biểu.")

    assert result.status == "invalid_output"
    assert result.error_code == error_code
    assert result.parsed is None


def test_provider_error_is_preserved(ranked_documents):
    client = MockClient(error_code=503)
    _, result = predict_naive_rag(client, StubRetriever(ranked_documents), "Phát biểu.")

    assert result is client.result
    assert result.status == "error" and result.error_code == 503
    assert result.parsed is None
    client.generate_structured.assert_called_once()


def test_retrieval_exception_prevents_generation():
    client = MockClient(response("NEI", []))
    error = RuntimeError("retrieval failed")
    retriever = StubRetriever(error=error)

    with pytest.raises(RuntimeError) as caught:
        predict_naive_rag(client, retriever, "Phát biểu.")

    assert caught.value is error
    client.generate_structured.assert_not_called()
