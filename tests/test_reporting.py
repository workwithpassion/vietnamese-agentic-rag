"""Offline tests for report assembly, validation, and artifact integrity."""

import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.citation_metrics import evaluate_citations
from evaluation.classification_metrics import evaluate_classification
from evaluation.diagnostics import diagnose_retrieval_classification
from evaluation.reliability_metrics import evaluate_reliability
from evaluation.reporting import (
    SCHEMA_VERSION,
    build_evaluation_report,
    fingerprint_evaluation_report,
    normalize_json_value,
    serialize_evaluation_report,
    validate_evaluation_report,
    verify_artifact_integrity,
)
from evaluation.resource_metrics import (
    LATENCY_FIELDS,
    evaluate_resources,
    evaluate_session_resources,
    summarize_latency_distribution,
)
from evaluation.retrieval_metrics import evaluate_retrieval_observations

DIGEST = "a" * 64


def _applicable(metrics, **extra):
    return {"applicable": True, "reason": None, "metrics": metrics, **extra}


def _unavailable():
    return {"applicable": False, "reason": "No observations of this type in the method design.", "metrics": None}


@pytest.fixture
def report_inputs():
    gold = pd.DataFrame({
        "record_id": ["a", "b", "c"],
        "verdict": ["SUPPORTED", "NEI", "REFUTED"],
        "source_document_id": ["s1", "s2", "s3"],
    })
    attempts = pd.DataFrame({
        "record_id": ["a", "b", "a"],
        "attempt_index": [1, 2, 3],
        "status": ["error", "ok", "ok"],
        "predicted_verdict": [None, "NEI", "SUPPORTED"],
        "total_tokens": [None, 0, 5],
        "retrieval_calls": [1, 1, 1],
        "latency_seconds": [0.5, 0.25, 1.25],
        "pipeline_seconds": [None, None, None],
    })
    selected, resources = evaluate_resources(attempts)
    classified, classification = evaluate_classification(gold, selected)
    _, reliability = evaluate_reliability(gold, attempts)
    ranked, scopes = evaluate_retrieval_observations(
        gold, pd.DataFrame({"record_id": ["c", "b", "a"], "retrieved_ids": [[], [], ["s1"]]}),
        retrieval_depth=2, cutoffs=(1, 2),
    )
    _, citation = evaluate_citations(gold, pd.DataFrame({
        "record_id": ["a"], "status": ["ok"], "retrieved_ids": [["s1"]],
        "parsed": [{"verdict": "SUPPORTED", "explanation": "Demo.", "evidence_ids": ["s1"]}],
    }))
    _, diagnostics = diagnose_retrieval_classification(classified, ranked)
    distributions = {
        (field, scope): summarize_latency_distribution(frame[field])
        for field in LATENCY_FIELDS
        for scope, frame in (("all_attempts", attempts), ("selected_valid", selected))
    }
    session = evaluate_session_resources(pd.DataFrame({
        "session_id": ["initial"], "batch_seconds": [0], "model_load_seconds": [None],
    }))
    return {
        "metadata": {
            "experiment": "demo-v8", "method": "Future method", "provider": "offline",
            "dataset_id": "fixture", "dataset_revision": "rev", "split": "dev", "result_status": "demo",
            "planned_samples": 3, "pilot_record_ids": ("a", "b", "c"), "pilot_fingerprint": DIGEST,
            "dataset_fingerprints": {"fixture": DIGEST}, "prompt_sha256": DIGEST,
            "model_configuration": {"label": "demo"}, "retrieval_depth": 2,
        },
        "workload_ids": ["a", "b", "c"], "classification": classification,
        "retrieval": _applicable({scope["scope"]: scope for scope in scopes}, retrieval_depth=2),
        "citation": _applicable(citation), "diagnostics": _applicable(diagnostics),
        "attempt_level": resources, "latency_distribution": distributions, "session_level": session,
        "reliability": reliability, "provenance": {
            "historical_sessions": [{"source": {"sha": None, "origin": "unknown"}}], "artifacts": [],
            "evaluation_source": {"origin": "git", "sha": "1" * 40, "dirty": True},
        },
        "limitations": ["Synthetic fixture."],
    }


@pytest.fixture
def report(report_inputs):
    return build_evaluation_report(**report_inputs)


def test_builds_future_method_report_and_keeps_evaluator_inputs_isolated(report_inputs):
    before = deepcopy(report_inputs)
    report = build_evaluation_report(**report_inputs)
    assert report_inputs == before
    assert report["schema_version"] == SCHEMA_VERSION and len(report) == 10
    assert report["metadata"]["method"] == "Future method"
    assert report["metadata"]["pilot_record_ids"] == ["a", "b", "c"]
    assert report["retrieval"]["metrics"]["all_dev"]["num_samples"] == 3
    assert report["classification"]["valid_predictions"] == 2
    assert report["resources"]["latency_distribution"]["latency_seconds"]["all_attempts"]["observed_count"] == 3
    assert report["resources"]["attempt_level"]["total_tokens"]["missing_count"] == 1
    assert report["resources"]["attempt_level"]["pipeline_seconds"]["recorded_total"] is None
    assert report["resources"]["session_level"]["batch_seconds"]["recorded_total"] == 0
    report["metadata"]["model_configuration"]["label"] = "modified"
    report["resources"]["attempt_level"]["total_tokens"]["recorded_total"] = 99
    assert report_inputs == before


@pytest.mark.parametrize("enabled", ["retrieval", "citation", "diagnostics"])
def test_applicability_is_explicit_and_independent(report_inputs, enabled):
    for section in ("retrieval", "citation", "diagnostics"):
        if section != enabled:
            report_inputs[section] = _unavailable()
    if enabled != "retrieval":
        report_inputs["attempt_level"]["retrieval_calls"] = dict(
            report_inputs["attempt_level"]["retrieval_calls"],
            recorded_total=0, observed_mean=0, selected_valid_total=0, mean_per_valid_prediction=0,
            observed_cost_per_completed_record=0, failed_recorded_total=0, observed_failure_cost_share=None,
        )
    report = build_evaluation_report(**report_inputs)
    assert report[enabled]["applicable"]
    for section in ("retrieval", "citation", "diagnostics"):
        if section != enabled:
            assert report[section]["applicable"] is False
            assert report[section]["metrics"] is None


def test_empty_workload_keeps_undefined_metrics():
    gold = attempts = pd.DataFrame()
    selected, resources = evaluate_resources(attempts)
    _, classification = evaluate_classification(gold, selected.astype({"record_id": object}))
    _, reliability = evaluate_reliability(gold, attempts)
    report = build_evaluation_report(
        metadata={
            "experiment": "empty", "method": "new", "provider": "none", "dataset_id": "fixture",
            "dataset_revision": "rev", "split": "dev", "result_status": "demo", "pilot_record_ids": [],
            "planned_samples": 0, "prompt_sha256": DIGEST, "pilot_fingerprint": DIGEST,
            "dataset_fingerprints": {}, "model_configuration": {}, "retrieval_depth": None,
        },
        workload_ids=[], classification=classification, retrieval=_unavailable(), citation=_unavailable(),
        diagnostics=_unavailable(), attempt_level=resources, latency_distribution={
            (field, scope): summarize_latency_distribution(pd.Series(dtype=float))
            for field in LATENCY_FIELDS for scope in ("all_attempts", "selected_valid")
        },
        session_level=evaluate_session_resources(pd.DataFrame()), reliability=reliability,
        provenance={"artifacts": [], "historical_sessions": [],
                    "evaluation_source": {"origin": "unknown", "sha": None, "dirty": None}}, limitations=[],
    )
    assert report["classification"]["valid_only_accuracy"] is None
    assert report["resources"]["attempt_level"]["retrieval_calls"]["recorded_total"] is None
    report["reliability"].update(total_attempts=1, failed_attempts=1, additional_attempts=1)
    with pytest.raises(ValueError, match="accounting"):
        validate_evaluation_report(report)


@pytest.mark.parametrize(("path", "value", "message"), [
    (("schema_version",), "1.0", "schema_version"),
    (("classification", "valid_predictions"), 1, "Classification/reliability"),
    (("classification", "correct_predictions"), True, "integer"),
    (("reliability", "additional_attempts"), 0, "accounting"),
    (("reliability", "unresolved_attempted"), 1, "accounting"),
    (("reliability", "recovery_rate"), 0, "recovery_rate"),
    (("metadata", "pilot_record_ids"), ["a", "a", "c"], "workload IDs"),
    (("metadata", "prompt_sha256"), "wrong", "SHA-256"),
    (("resources", "attempt_level", "total_tokens", "missing_count"), 0, "total_tokens"),
    (("resources", "attempt_level", "total_tokens", "total_observations"), 4, "population"),
    (("resources", "attempt_level", "total_tokens", "selected_valid_observed_count"), 3, "population"),
    (("resources", "attempt_level", "total_tokens", "failed_missing_count"), 0, "scope observations"),
    (("resources", "attempt_level", "pipeline_seconds", "recorded_total"), 0, "undefined"),
    (("resources", "latency_distribution", "latency_seconds", "all_attempts", "observed_count"), 0, "observation counts"),
    (("resources", "latency_distribution", "latency_seconds", "all_attempts", "p90"), 99, "order bounds"),
    (("resources", "session_level", "session_count"), 2, "Session count"),
    (("retrieval", "metrics", "all_dev", "retrieval_unobserved"), 1, "observation counts"),
    (("retrieval", "metrics", "all_dev", "hits@1"), 4, "population"),
    (("retrieval", "metrics", "all_dev", "mrr@2"), 2, "range"),
    (("citation", "metrics", "citation_valid_rate"), 1 + 1e-13, "range"),
    (("retrieval", "metrics", "all_dev", "hits@3"), 0, "exceeds recorded depth"),
    (("retrieval", "retrieval_depth"), 1, "disagrees with metadata"),
    (("citation", "metrics", "citation_invalid_count"), 1, "partition"),
    (("citation", "metrics", "source_cited_count"), 2, "population"),
    (("diagnostics", "metrics", "group_counts", "hit_correct"), 2, "partition"),
    (("diagnostics", "metrics", "conditional_accuracy", "hit", "samples"), 3, "disagree with groups"),
    (("diagnostics", "metrics", "excluded_records"), 0, "exclusions"),
    (("provenance", "evaluation_source", "origin"), "unknown", "Unknown evaluation provenance"),
])
def test_rejects_inconsistent_report_fields(report, path, value, message):
    target = report
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_evaluation_report(report)


def test_rejects_present_metrics_for_non_applicable_section(report):
    report["metadata"]["retrieval_depth"] = None
    report["retrieval"] = {**_unavailable(), "metrics": {"hit@5": 0.0}}
    with pytest.raises(ValueError, match="Non-applicable retrieval"):
        validate_evaluation_report(report)


def test_missing_required_fields(report):
    del report["metadata"]["model_configuration"]
    with pytest.raises(ValueError, match="missing required fields.*model_configuration"):
        validate_evaluation_report(report)


def test_actual_order_and_fingerprint_references_are_checked(report_inputs, report):
    with pytest.raises(ValueError, match="Ordered evaluation workload"):
        build_evaluation_report(**dict(report_inputs, workload_ids=["b", "a", "c"]))
    with pytest.raises(ValueError, match="differs from reference"):
        validate_evaluation_report(report, fingerprint_references={"prompt_sha256": "b" * 64})


def test_validation_runs_in_optimized_python(report):
    report["classification"]["valid_predictions"] = 1
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-O", "-c", """
import json, sys
sys.path.insert(0, "src")
from evaluation.reporting import validate_evaluation_report
try:
    validate_evaluation_report(json.load(sys.stdin))
except ValueError:
    sys.exit(0)
sys.exit("Optimized Python accepted an inconsistent report")
"""],
        cwd=root, input=serialize_evaluation_report(report), capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr.decode()


@pytest.mark.parametrize(("payload", "error"), [
    ({"value": float("nan")}, ValueError),
    ({"value": float("inf")}, ValueError),
    ({"value": -float("inf")}, ValueError),
    ({("invalid", "key"): 1}, TypeError),
    ({"value": {"unsupported"}}, TypeError),
    ({"value": object()}, TypeError),
    ({"value": np.longdouble("nan")}, ValueError),
])
def test_rejects_invalid_json_values(payload, error):
    with pytest.raises(error):
        serialize_evaluation_report(payload)


def test_normalization_round_trip_unicode_hash_and_key_order(report):
    payload = {
        "label": "Ti\u1ebfng Vi\u1ec7t", "tuple": (np.int64(3), np.longdouble(0.25), np.bool_(True)),
        "matrix": np.array([[1, 2]]), "scalar_array": np.array(5), "missing": pd.NA,
    }
    native = normalize_json_value(payload)
    assert native == {
        "label": "Ti\u1ebfng Vi\u1ec7t", "tuple": [3, 0.25, True],
        "matrix": [[1, 2]], "scalar_array": 5, "missing": None,
    }
    encoded = serialize_evaluation_report(payload)
    assert native["label"].encode() in encoded
    assert encoded == serialize_evaluation_report(dict(reversed(list(payload.items()))))
    assert fingerprint_evaluation_report(payload) == fingerprint_evaluation_report(native)
    assert fingerprint_evaluation_report(payload) != fingerprint_evaluation_report(dict(native, label="other"))
    assert json.loads(encoded) == native
    report_bytes = serialize_evaluation_report(report)
    restored = json.loads(report_bytes)
    validate_evaluation_report(restored)
    assert restored == report and serialize_evaluation_report(restored) == report_bytes


@pytest.mark.parametrize("kind", ["raw_file_sha256", "canonical_json_sha256"])
def test_artifact_digest_kinds_and_raw_size(workspace_tmp_path, kind):
    folder = workspace_tmp_path / "artifacts"
    folder.mkdir()
    path = folder / "source.json"
    raw = b'{ "z": 3, "a": 0 }\n'
    path.write_bytes(raw)
    name = "artifacts/source.json"
    content = raw if kind == "raw_file_sha256" else b'{"a":0,"z":3}'
    digest = hashlib.sha256(content).hexdigest()
    expected = {"sha256": digest, "hash_kind": kind, "size_bytes": len(raw)}
    ref = {"path": name, **expected}
    assert verify_artifact_integrity(workspace_tmp_path, "artifacts", [ref], {name: expected}) == {name: digest}
    with pytest.raises(ValueError, match="size mismatch"):
        verify_artifact_integrity(workspace_tmp_path, "artifacts", [dict(ref, size_bytes=5)], {name: expected})
    path.write_bytes(raw.replace(b"3", b"4"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_artifact_integrity(workspace_tmp_path, "artifacts", [ref], {name: expected})


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/drive", "a\\file", "a//file", "a/./file", "a/../file"])
def test_artifact_paths_must_be_portable_and_contained(workspace_tmp_path, name):
    (workspace_tmp_path / "artifacts").mkdir()
    with pytest.raises(ValueError, match="artifact path"):
        verify_artifact_integrity(workspace_tmp_path, "artifacts", [
            {"path": name, "sha256": DIGEST, "hash_kind": "raw_file_sha256"},
        ], {})


def test_artifacts_require_valid_hash_allowlist_and_designated_root(workspace_tmp_path):
    (workspace_tmp_path / "artifacts").mkdir()
    (workspace_tmp_path / "sibling").write_bytes(b"bytes")
    reference = {"path": "sibling", "sha256": DIGEST, "hash_kind": "raw_file_sha256"}
    with pytest.raises(ValueError, match="Invalid SHA-256"):
        verify_artifact_integrity(workspace_tmp_path, "artifacts", [dict(reference, sha256="bad")], {})
    with pytest.raises(ValueError, match="Unexpected or missing"):
        verify_artifact_integrity(workspace_tmp_path, "artifacts", [reference], {})
    with pytest.raises(ValueError, match="outside designated root"):
        verify_artifact_integrity(workspace_tmp_path, "artifacts", [reference], {"sibling": reference})
