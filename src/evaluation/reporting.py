"""Assemble and validate reproducible reports from shared evaluator outputs."""

import hashlib
import json
import re
from collections.abc import Sequence
from math import isclose, isfinite
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from .diagnostics import DIAGNOSTIC_GROUPS
from .resource_metrics import (
    COUNT_FIELDS,
    LATENCY_FIELDS,
    RESOURCE_FIELDS,
    SESSION_FIELDS,
)

SCHEMA_VERSION = "1.1"
_SECTIONS = {
    "schema_version", "metadata", "classification", "retrieval", "citation",
    "diagnostics", "resources", "reliability", "provenance", "limitations",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_RETRIEVAL_METRIC = re.compile(r"(hits|hit|mrr)@([1-9][0-9]*)")
_HASH_KINDS = {"raw_file_sha256", "canonical_json_sha256"}


def normalize_json_value(value):
    """Copy a value into native JSON types. pandas.NA is an explicit null."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return int(value)
    if isinstance(value, np.floating):
        return normalize_json_value(float(value))
    if isinstance(value, np.ndarray):
        return normalize_json_value(value.tolist())
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        return {str(key): normalize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_json_value(item) for item in value]
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Non-finite JSON number")
        return value
    if isinstance(value, (str, bool, int)):
        return value
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")


def serialize_evaluation_report(report: dict) -> bytes:
    """Serialize a payload using the project's deterministic JSON convention."""
    return json.dumps(
        normalize_json_value(report), ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def fingerprint_evaluation_report(report: dict) -> str:
    """Return the SHA-256 of the deterministic payload bytes."""
    return hashlib.sha256(serialize_evaluation_report(report)).hexdigest()


def build_evaluation_report(
    *, metadata: dict, workload_ids: Sequence[str], classification: dict, retrieval: dict,
    citation: dict, diagnostics: dict, attempt_level: dict, latency_distribution: dict,
    session_level: dict, reliability: dict, provenance: dict, limitations: Sequence[str],
    fingerprint_references: dict | None = None,
) -> dict:
    """Copy existing summaries and validate them against the evaluated workload.

    Pass separate applicability declarations for retrieval, citation and
    diagnostics. Latency input maps (field, scope) pairs to summaries. The
    result contains only JSON types and owns its nested containers.
    """
    latency = {}
    for pair, summary in latency_distribution.items():
        if not isinstance(pair, tuple) or len(pair) != 2 or not all(isinstance(part, str) for part in pair):
            raise ValueError("Latency keys must be (field, scope) pairs")
        field, scope = pair
        latency.setdefault(field, {})[scope] = summary
    report = normalize_json_value({
        "schema_version": SCHEMA_VERSION, "metadata": metadata,
        "classification": classification, "retrieval": retrieval, "citation": citation,
        "diagnostics": diagnostics, "resources": {
            "attempt_level": attempt_level, "latency_distribution": latency, "session_level": session_level,
        },
        "reliability": reliability, "provenance": provenance, "limitations": limitations,
    })
    validate_evaluation_report(report, workload_ids=workload_ids, fingerprint_references=fingerprint_references)
    return report


def _check(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _object(value, label: str, required=()) -> dict:
    _check(isinstance(value, dict), f"{label} must be an object")
    missing = set(required) - value.keys()
    _check(not missing, f"{label} missing required fields: {sorted(missing)}")
    return value


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _count(value, label: str, maximum: int | None = None) -> int:
    _check(type(value) is int and 0 <= value and (maximum is None or value <= maximum),
           f"{label} must be a nonnegative integer within its population")
    return value


def _number(value, label: str, maximum: float | None = None) -> float:
    _check(type(value) in (int, float) and 0 <= value and (maximum is None or value <= maximum),
           f"{label} must be a nonnegative number within its range")
    return value


def _equals(actual, expected, label: str) -> None:
    if expected is None:
        _check(actual is None, f"{label} must be undefined")
    else:
        _number(actual, label)
        _check(isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), f"{label} is inconsistent")


def _equals_rate(actual, expected, label: str) -> None:
    if actual is not None:
        _number(actual, label, 1)
    _equals(actual, expected, label)


def _ratio(total, count: float) -> float | None:
    return total / count if total is not None and count else None


def _digest(value, label: str) -> None:
    _check(isinstance(value, str) and _SHA256.fullmatch(value), f"Invalid SHA-256 for {label}")


def validate_evaluation_report(
    report: dict, *, workload_ids: Sequence[str] | None = None,
    fingerprint_references: dict | None = None,
) -> None:
    """Raise ValueError or TypeError for invalid schema, summaries or references.

    Supply externally evaluated IDs and fingerprint references when available.
    Aggregate validation cannot establish the provenance of individual metrics.
    """
    report = _object(normalize_json_value(report), "report", _SECTIONS)
    _check(report.keys() == _SECTIONS, "Unexpected top-level report sections")
    _check(report["schema_version"] == SCHEMA_VERSION, "Unsupported report schema_version")
    metadata = report["metadata"]
    planned = _validate_metadata(metadata, workload_ids, fingerprint_references)
    reliability = _validate_classification_reliability(report["classification"], report["reliability"], planned)
    session_count = _validate_provenance(report["provenance"])
    _validate_resources(report["resources"], reliability, session_count)
    retrieval = _applicable_metrics(report["retrieval"], "retrieval")
    depth = report["retrieval"].get("retrieval_depth")
    if retrieval is not None:
        _check(type(depth) is int and depth == metadata["retrieval_depth"], "Retrieval depth disagrees with metadata")
        _validate_retrieval(retrieval, planned, metadata)
    else:
        _check(depth is None, "Non-applicable retrieval metrics must have no section depth")

    citation = _applicable_metrics(report["citation"], "citation")
    if citation is not None:
        _validate_citation(citation, planned)
    diagnostics = _applicable_metrics(report["diagnostics"], "diagnostics")
    if diagnostics is not None:
        _validate_diagnostics(diagnostics, planned, reliability)
    limitations = report["limitations"]
    _check(isinstance(limitations, list) and all(map(_text, limitations)), "Invalid limitations")


def _validate_metadata(metadata, workload_ids, references) -> int:
    text_fields = ("experiment", "method", "provider", "dataset_id", "dataset_revision", "split", "result_status")
    _object(metadata, "metadata", (
        *text_fields, "planned_samples", "pilot_record_ids", "dataset_fingerprints",
        "pilot_fingerprint", "prompt_sha256", "model_configuration", "retrieval_depth",
    ))
    for field in text_fields:
        _check(_text(metadata[field]), f"Invalid metadata.{field}")
    depth = metadata["retrieval_depth"]
    _check(depth is None or (type(depth) is int and depth > 0), "Invalid metadata retrieval depth")
    if metadata.get("retrieval_configuration") is not None:
        configuration = _object(metadata["retrieval_configuration"], "retrieval_configuration")
        if "top_k" in configuration:
            _check(type(configuration["top_k"]) is int and configuration["top_k"] == depth,
                   "Retrieval configuration disagrees with recorded depth")
    _object(metadata["model_configuration"], "metadata.model_configuration")
    fingerprints = _object(metadata["dataset_fingerprints"], "metadata.dataset_fingerprints")
    for name, digest in fingerprints.items():
        _digest(digest, f"dataset fingerprint {name}")
    for field in ("pilot_fingerprint", "prompt_sha256"):
        _digest(metadata[field], field)
    planned = _count(metadata["planned_samples"], "metadata.planned_samples")
    ids = metadata["pilot_record_ids"]
    _check(isinstance(ids, list) and all(map(_text, ids)) and len(ids) == len(set(ids)) == planned,
           "Invalid or duplicate metadata workload IDs")
    if workload_ids is not None:
        _check(ids == list(workload_ids), "Ordered evaluation workload does not match report IDs")
    if references is not None:
        _object(references, "fingerprint references")
        for field, expected in references.items():
            _check(field in {"pilot_fingerprint", "prompt_sha256", "dataset_fingerprints"},
                   f"Unexpected fingerprint reference: {field}")
            _check(metadata[field] == expected, f"Report {field} differs from reference")
    return planned


def _validate_classification_reliability(classification, reliability, planned: int) -> dict:
    fields = (
        "planned", "unique_attempted", "not_attempted", "total_attempts", "failed_attempts",
        "additional_attempts", "first_attempt_success_count", "first_attempt_failed_records",
        "final_valid_predictions", "recovered_records", "unresolved_attempted", "first_attempt_correct", "final_correct",
    )
    rates = ("attempt_coverage", "attempt_failure_rate", "first_attempt_success_rate", "final_completion_rate",
             "recovery_rate", "first_attempt_accuracy_all", "final_accuracy_all")
    r = _object(reliability, "reliability", (*fields, *rates))
    for field in fields:
        _count(r[field], f"reliability.{field}")
    attempted, total, failed = r["unique_attempted"], r["total_attempts"], r["failed_attempts"]
    first, final = r["first_attempt_success_count"], r["final_valid_predictions"]
    first_failed, recovered = r["first_attempt_failed_records"], r["recovered_records"]
    unresolved = r["unresolved_attempted"]
    checks = (
        r["planned"] == planned == attempted + r["not_attempted"],
        attempted == final + unresolved,
        final == first + recovered,
        first_failed == recovered + unresolved,
        total == attempted + r["additional_attempts"],
        bool(total) == bool(attempted),
        first_failed <= failed <= total - final,
        0 <= r["first_attempt_correct"] <= first,
        r["first_attempt_correct"] <= r["final_correct"] <= r["first_attempt_correct"] + recovered,
    )
    _check(all(checks), "Reliability counts violate workload or attempt accounting")
    for key, numerator, denominator in (
        ("attempt_coverage", attempted, planned), ("attempt_failure_rate", failed, total),
        ("first_attempt_success_rate", first, planned), ("final_completion_rate", final, planned),
        ("recovery_rate", recovered, first_failed), ("first_attempt_accuracy_all", r["first_attempt_correct"], planned),
        ("final_accuracy_all", r["final_correct"], planned),
    ):
        _equals_rate(r[key], _ratio(numerator, denominator), f"reliability.{key}")

    expected = {
        "planned": planned, "attempted": attempted, "valid_predictions": final,
        "not_attempted": r["not_attempted"], "unresolved_attempted": unresolved,
        "correct_predictions": r["final_correct"],
    }
    c = _object(classification, "classification", (*expected, "correct_over_planned",
                                                  "valid_only_accuracy", "valid_only_macro_f1"))
    for key, value in expected.items():
        _check(_count(c[key], f"classification.{key}") == value, f"Classification/reliability mismatch for {key}")
    _equals_rate(c["correct_over_planned"], r["final_accuracy_all"], "classification.correct_over_planned")
    _equals_rate(c["valid_only_accuracy"], _ratio(r["final_correct"], final), "classification.valid_only_accuracy")
    if final:
        _number(c["valid_only_macro_f1"], "classification.valid_only_macro_f1", 1)
    else:
        _equals(c["valid_only_macro_f1"], None, "classification.valid_only_macro_f1")
    return r


def _validate_observations(value, label: str, population: int, *, integer: bool = False) -> tuple[int, float | None]:
    value = _object(value, label, ("total_observations", "observed_count", "missing_count",
                                   "observation_rate", "recorded_total", "observed_mean"))
    _check(_count(value["total_observations"], label) == population, f"{label} population mismatch")
    observed = _count(value["observed_count"], f"{label}.observed_count", population)
    missing = _count(value["missing_count"], f"{label}.missing_count", population)
    _check(observed + missing == population, f"{label} observed and missing counts do not partition its population")
    total = _observed_total(value["recorded_total"], observed, label, integer)
    _equals_rate(value["observation_rate"], _ratio(observed, population), f"{label}.observation_rate")
    _equals(value["observed_mean"], _ratio(total, observed), f"{label}.observed_mean")
    return observed, total


def _observed_total(value, observed: int, label: str, integer: bool):
    if not observed:
        _equals(value, None, f"{label} total")
        return None
    return _count(value, f"{label} total") if integer else _number(value, f"{label} total")


def _validate_resources(resources, reliability: dict, sessions: int) -> None:
    resources = _object(resources, "resources", ("attempt_level", "latency_distribution", "session_level"))
    attempts = _object(resources["attempt_level"], "attempt_level", RESOURCE_FIELDS)
    latency = _object(resources["latency_distribution"], "latency_distribution", LATENCY_FIELDS)
    session = _object(resources["session_level"], "session_level", ("session_count", *SESSION_FIELDS))
    _check(_count(session["session_count"], "session_count") == sessions, "Session count disagrees with provenance")
    for field in SESSION_FIELDS:
        _validate_observations(session[field], field, sessions)

    total, final, failed = (reliability[key] for key in ("total_attempts", "final_valid_predictions", "failed_attempts"))
    for field in RESOURCE_FIELDS:
        stats = _object(attempts[field], field, (
            "selected_valid_observed_count", "selected_valid_total", "mean_per_valid_prediction",
            "observed_cost_per_completed_record", "failed_missing_count", "failed_recorded_total",
            "observed_failure_cost_share",
        ))
        integer = field in COUNT_FIELDS
        seen, recorded = _validate_observations(stats, field, total, integer=integer)
        selected = _count(stats["selected_valid_observed_count"], f"{field}.selected_valid_observed_count", final)
        failed_seen = failed - _count(stats["failed_missing_count"], f"{field}.failed_missing_count", failed)
        _check(selected <= seen and failed_seen <= seen and selected + failed_seen <= seen
               and seen - selected - failed_seen <= total - final - failed,
               f"{field} scope observations cannot fit the attempt population")
        selected_total = _observed_total(stats["selected_valid_total"], selected, f"{field} selected-valid", integer)
        failed_total = _observed_total(stats["failed_recorded_total"], failed_seen, f"{field} failed", integer)
        if seen:
            scoped_total = (selected_total or 0) + (failed_total or 0)
            within = scoped_total <= recorded or (
                not integer and isclose(scoped_total, recorded, rel_tol=1e-12, abs_tol=1e-12)
            )
            if seen == selected + failed_seen:
                within = scoped_total == recorded if integer else isclose(
                    scoped_total, recorded, rel_tol=1e-12, abs_tol=1e-12,
                )
            _check(within, f"{field} scope totals disagree with recorded total")
        _equals_rate(stats["observed_failure_cost_share"], _ratio(failed_total, recorded),
                     f"{field}.observed_failure_cost_share")
        for key, expected in (
            ("mean_per_valid_prediction", _ratio(selected_total, selected)),
            ("observed_cost_per_completed_record", _ratio(recorded, final)),
        ):
            _equals(stats[key], expected, f"{field}.{key}")
        if field in LATENCY_FIELDS:
            scopes = _object(latency[field], field, ("all_attempts", "selected_valid"))
            _validate_latency(scopes["all_attempts"], f"{field}.all_attempts", seen, total, stats["observed_mean"])
            _validate_latency(scopes["selected_valid"], f"{field}.selected_valid", selected, final,
                              stats["mean_per_valid_prediction"])


def _validate_latency(stats, label: str, observed: int, population: int, mean) -> None:
    quantiles = ("p50", "p90", "p95", "max")
    stats = _object(stats, label, ("observed_count", "missing_count", "mean", *quantiles))
    _check(_count(stats["observed_count"], label) == observed
           and _count(stats["missing_count"], label) == population - observed, f"{label} observation counts mismatch")
    _equals(stats["mean"], mean, f"{label}.mean")
    if observed:
        numbers = [_number(stats[field], f"{label}.{field}") for field in quantiles]
        _check(numbers == sorted(numbers) and (mean <= numbers[-1] or isclose(mean, numbers[-1], rel_tol=1e-12)),
               f"{label} quantiles or mean exceed their order bounds")
    else:
        for field in quantiles:
            _equals(stats[field], None, f"{label}.{field}")


def _applicable_metrics(value, section: str) -> dict | None:
    value = _object(value, section, ("applicable", "reason", "metrics"))
    _check(type(value["applicable"]) is bool, f"{section}.applicable must be boolean")
    if value["applicable"]:
        _check(value["reason"] is None, f"Applicable {section} must have an empty reason")
        return _object(value["metrics"], f"{section}.metrics")
    _check(_text(value["reason"]) and value["metrics"] is None,
           f"Non-applicable {section} requires an explanation and null metrics")
    return None


def _validate_retrieval(metrics: dict, planned: int, metadata: dict) -> None:
    depth = metadata["retrieval_depth"]
    _check(type(depth) is int and depth > 0, "Applicable retrieval requires a positive integer depth")
    _check(bool(metrics), "Applicable retrieval requires metric scopes")
    for name, scope in metrics.items():
        scope = _object(scope, f"retrieval.{name}",
                        ("planned", "num_samples", "retrieval_unobserved", "mean_retrieved_documents"))
        population = _count(scope["planned"], f"retrieval.{name}.planned", planned)
        if name == "all_dev":
            _check(population == planned, "all_dev scope must cover the planned workload")
        observed = _count(scope["num_samples"], f"retrieval.{name}.num_samples", population)
        unobserved = _count(scope["retrieval_unobserved"], f"retrieval.{name}.retrieval_unobserved", population)
        _check(population == observed + unobserved, f"Retrieval observation counts disagree in {name}")
        if observed:
            _number(scope["mean_retrieved_documents"], f"retrieval.{name}.mean_retrieved_documents", depth)
        else:
            _equals(scope["mean_retrieved_documents"], None, f"retrieval.{name}.mean_retrieved_documents")
        cutoffs = set()
        for key in scope:
            if key.startswith(("hits@", "hit@", "mrr@")):
                match = _RETRIEVAL_METRIC.fullmatch(key)
                _check(match, f"Invalid retrieval cutoff key: {key}")
                cutoffs.add(int(match[2]))
        _check(bool(cutoffs), f"Missing retrieval cutoffs in {name}")
        previous_hits = 0
        previous_mrr = 0
        for cutoff in sorted(cutoffs):
            _check(cutoff <= depth, f"Retrieval cutoff {cutoff} exceeds recorded depth")
            hit_count, hit_rate, mrr = (f"{field}@{cutoff}" for field in ("hits", "hit", "mrr"))
            _object(scope, name, (hit_count, hit_rate, mrr))
            hits = _count(scope[hit_count], f"retrieval.{name}.{hit_count}", observed)
            _check(hits >= previous_hits, f"Retrieval hit counts decrease in {name}")
            previous_hits = hits
            rate = _ratio(hits, observed)
            _equals_rate(scope[hit_rate], rate, f"retrieval.{name}.{hit_rate}")
            if observed:
                value = _number(scope[mrr], f"retrieval.{name}.{mrr}", 1)
                _check((value >= previous_mrr or isclose(value, previous_mrr, abs_tol=1e-12))
                       and (value <= rate or isclose(value, rate, abs_tol=1e-12))
                       and (value >= rate / cutoff or isclose(value, rate / cutoff, abs_tol=1e-12)),
                       f"Retrieval MRR disagrees with hits in {name}")
                previous_mrr = value
            else:
                _equals(scope[mrr], None, f"retrieval.{name}.{mrr}")


def _validate_citation(metrics: dict, planned: int) -> None:
    metrics = _object(metrics, "citation.metrics", (
        "checked_predictions", "citation_valid_count", "citation_invalid_count", "citation_valid_rate",
        "total_cited_ids", "eligible_source_citation_predictions", "source_cited_count",
        "source_citation_hit_rate", "mean_cited_documents_valid",
    ))
    checked = _count(metrics["checked_predictions"], "citation checked predictions", planned)
    valid = _count(metrics["citation_valid_count"], "citation valid predictions", checked)
    invalid = _count(metrics["citation_invalid_count"], "citation invalid predictions", checked)
    _check(checked == valid + invalid, "Citation counts do not partition checked predictions")
    eligible = _count(metrics["eligible_source_citation_predictions"], "citation eligible predictions", valid)
    cited = _count(metrics["source_cited_count"], "citation source cited count", eligible)
    total = _count(metrics["total_cited_ids"], "citation raw ID count")
    _check(total >= eligible and (checked or total == 0), "Citation raw ID count disagrees with checked predictions")
    _equals_rate(metrics["citation_valid_rate"], _ratio(valid, checked), "citation valid rate")
    _equals_rate(metrics["source_citation_hit_rate"], _ratio(cited, eligible), "citation source hit rate")
    if valid:
        average = _number(metrics["mean_cited_documents_valid"], "citation mean cited")
        _check(average <= total / valid or isclose(average, total / valid, rel_tol=1e-12, abs_tol=1e-12),
               "Citation mean exceeds total cited IDs")
    else:
        _equals(metrics["mean_cited_documents_valid"], None, "citation mean cited")


def _validate_diagnostics(metrics: dict, planned: int, reliability: dict) -> None:
    metrics = _object(metrics, "diagnostics.metrics", (
        "group_counts", "conditional_accuracy", "excluded_records", "exclusion_counts",
    ))
    groups = _object(metrics["group_counts"], "diagnostic groups", DIAGNOSTIC_GROUPS)
    _check(set(groups) == set(DIAGNOSTIC_GROUPS), "Unexpected diagnostic groups")
    for name, count in groups.items():
        _count(count, f"diagnostics.{name}", planned)
    _check(sum(groups.values()) == planned, "Diagnostic groups do not partition planned workload")
    _check(groups["not_attempted"] == reliability["not_attempted"]
           and groups["unresolved_inference"] == reliability["unresolved_attempted"],
           "Diagnostic groups disagree with reliability outcomes")
    _check(groups["hit_correct"] + groups["miss_correct"] <= reliability["final_correct"]
           and groups["hit_incorrect"] + groups["miss_incorrect"]
           <= reliability["final_valid_predictions"] - reliability["final_correct"],
           "Diagnostic groups disagree with valid classification outcomes")
    exclusions = _object(metrics["exclusion_counts"], "diagnostic exclusions", DIAGNOSTIC_GROUPS[4:])
    for name, count in exclusions.items():
        _count(count, f"diagnostic exclusions.{name}", planned)
    _check(exclusions == {name: groups[name] for name in DIAGNOSTIC_GROUPS[4:]}
           and _count(metrics["excluded_records"], "excluded records", planned) == sum(exclusions.values()),
           "Diagnostic exclusions disagree with groups")
    conditions = _object(metrics["conditional_accuracy"], "conditional accuracy", ("hit", "miss"))
    for outcome in ("hit", "miss"):
        stats = _object(conditions[outcome], f"conditional {outcome}", ("samples", "correct_count", "accuracy"))
        correct = groups[f"{outcome}_correct"]
        population = correct + groups[f"{outcome}_incorrect"]
        _check(_count(stats["samples"], outcome) == population
               and _count(stats["correct_count"], outcome) == correct,
               f"Conditional {outcome} counts disagree with groups")
        _equals_rate(stats["accuracy"], _ratio(correct, population), f"conditional {outcome} accuracy")


def _portable_path(value) -> PurePosixPath:
    _check(_text(value) and not any(ch in value for ch in "\\:\x00")
           and all(part not in ("", ".", "..") for part in value.split("/")),
           f"Invalid portable artifact path: {value!r}")
    return PurePosixPath(value)


def _artifact(value: dict) -> PurePosixPath:
    value = _object(value, "artifact", ("path", "sha256", "hash_kind"))
    path = _portable_path(value["path"])
    _digest(value["sha256"], str(path))
    _check(value["hash_kind"] in _HASH_KINDS, f"Unsupported artifact hash kind for {path}")
    if "size_bytes" in value:
        _count(value["size_bytes"], f"{path} size_bytes")
    return path


def _validate_provenance(provenance) -> int:
    p = _object(provenance, "provenance", ("artifacts", "historical_sessions", "evaluation_source"))
    _check(isinstance(p["artifacts"], list), "Provenance artifacts must be a list")
    paths = [_artifact(value) for value in p["artifacts"]]
    _check(len(set(paths)) == len(paths), "Duplicate artifact references")
    sessions = p["historical_sessions"]
    _check(isinstance(sessions, list) and all(isinstance(session, dict) for session in sessions),
           "Historical sessions must be a list of objects")
    current = _object(p["evaluation_source"], "evaluation source", ("origin", "sha", "dirty"))
    origin, sha, dirty = current["origin"], current["sha"], current["dirty"]
    _check(dirty is None or type(dirty) is bool, "Invalid Git dirty flag")
    if origin == "unknown":
        _check(sha is None and dirty is None, "Unknown evaluation provenance requires null SHA and dirty flag")
    else:
        _check(origin in ("git", "snapshot (manifest verified)") and isinstance(sha, str) and _GIT_SHA.fullmatch(sha),
               "Invalid evaluation source provenance")
        if origin == "snapshot (manifest verified)":
            _digest(current.get("manifest_sha256"), "evaluation source manifest")
    return len(sessions)


def verify_artifact_integrity(
    repository_root: Path, artifact_root: str, references: list[dict], expected: dict[str, dict],
) -> dict[str, str]:
    """Verify an exact, trusted allowlist of repository-relative artifact paths.

    Digests can target raw file bytes or deterministic JSON bytes. Optional
    size_bytes always measures raw bytes. Files are read without rewriting.
    """
    root = repository_root.resolve(strict=True)
    artifact_directory = (root / _portable_path(artifact_root)).resolve()
    _check(artifact_directory.is_relative_to(root) and artifact_directory.is_dir(),
           "Artifact root must be a directory within the repository")
    indexed = {_artifact(reference).as_posix(): reference for reference in references}
    _check(len(indexed) == len(references), "Duplicate artifact references")
    _check(indexed.keys() == expected.keys(), "Unexpected or missing artifact paths")
    verified = {}
    for name, reference in indexed.items():
        trust = expected[name]
        _artifact({**trust, "path": name})
        _check(reference["hash_kind"] == trust["hash_kind"] and reference["sha256"] == trust["sha256"],
               f"Artifact reference disagrees with expected digest: {name}")
        relative = _portable_path(name)
        _check(relative.is_relative_to(_portable_path(artifact_root)), f"Artifact is outside designated root: {name}")
        path = (root / relative).resolve()
        _check(path.is_relative_to(artifact_directory) and path.is_file(), f"Invalid artifact file: {name}")
        raw = path.read_bytes()
        for entry in (trust, reference):
            _check(entry.get("size_bytes", len(raw)) == len(raw), f"Artifact size mismatch: {name}")
        payload = raw if trust["hash_kind"] == "raw_file_sha256" else serialize_evaluation_report(json.loads(raw))
        digest = hashlib.sha256(payload).hexdigest()
        _check(digest == trust["sha256"], f"Artifact SHA-256 mismatch: {name}")
        verified[name] = digest
    return verified
