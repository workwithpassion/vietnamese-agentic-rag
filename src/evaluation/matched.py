"""Offline replay of the frozen matched pilot; no retrieval or generation calls."""

import io
import json
import re
from collections import Counter
from math import isclose
from pathlib import Path

import pandas as pd

from evaluation import (
    citation_metrics,
    classification_metrics,
    diagnostics,
    reliability_metrics,
    reporting,
    resource_metrics,
    retrieval_metrics,
)
from llm.schemas import (
    DirectVerificationResult,
    VerificationResult,
    validate_structured_output,
)
from scripts.check_reproducibility import PACKAGES, installed_version, source_info
from verification.matched_protocol import (
    PROTOCOL_PATH,
    PROTOCOL_SHA256,
    canonical_bytes,
    execution_schedule,
    load_protocol,
    sha256,
    validate_protocol,
)
from verification.matched_runner import _read_journal

ARTIFACT_DIR = PROTOCOL_PATH.parent
EXECUTING_SHA = "e5d02a74df625c352ea03fc2d98cad6dc547bfc3"
FROZEN_FILES = {
    "protocol.json": (2587, PROTOCOL_SHA256),
    "execution.jsonl": (296993, "4f25d0c49680e6f516fc129d48c36501abcf17680b41f1455c2d2c2f579c991c"),
    "reports/b1_qwen.json": (12794, "a3cd62c5a0b0b336bcab4821294ffdc2bc5eb2c112a55dd0388be71ccd433d14"),
    "reports/b2_qwen.json": (15134, "248b93ee9dd4cea04b494194234d92276c42da32dfdb2f5b6e33868506c36065"),
    "reports/b1_gemini.json": (12235, "e0100816a792d9b4b638dbf5f1e487cb364556883acf1b82cf14f7719ed5e58d"),
    "reports/b2_gemini.json": (14809, "280166eeb75ae331c7955386a6063a9ad73d8fe05e1108cfddb9363166a83be3"),
}
LIMITATIONS = [
    "Balanced development pilot of 30 claims; not a formal benchmark.",
    "Distinct B1/B2 prompts and schemas prevent isolated retrieval causality.",
    "Source recovery and citation validity do not establish semantic grounding.",
    "Provider sessions contain both methods; per-method session timings are not measured.",
    "Missing usage measurements are not zero.",
]
GEMINI_LIMITATION = (
    "API failures substantially reduce coverage. Valid-only metrics are subject to selection bias. "
    "Model alias is not pinned."
)


def artifact_references(root: Path) -> list[dict]:
    expected = {
        (ARTIFACT_DIR / name).as_posix(): {
            "size_bytes": size, "sha256": digest, "hash_kind": "raw_file_sha256",
        }
        for name, (size, digest) in FROZEN_FILES.items()
    }
    refs = [{"path": path, **entry} for path, entry in expected.items()]
    reporting.verify_artifact_integrity(root, ARTIFACT_DIR.as_posix(), refs, expected)
    return refs


def read_complete_journal(raw: bytes, protocol: dict) -> tuple[list[dict], dict]:
    """Reuse the resume validator, then require the complete two-session pilot."""
    validate_protocol(protocol)
    schedule = execution_schedule(protocol)
    completed, _ = _read_journal(io.BytesIO(raw), schedule, protocol["backbones"])
    if completed != len(schedule):
        raise ValueError("Incomplete matched journal")
    events = [json.loads(line)["event"] for line in raw.splitlines()]
    sessions = {event["provider"]: event for event in events if event["kind"] == "session"}
    if len(events) != 242 or list(sessions) != ["Qwen", "Gemini"]:
        raise ValueError("Expected 242 events and one session per provider")
    for provider, session in sessions.items():
        source = session["metadata"]["source"]
        if (
            source["sha"] != EXECUTING_SHA
            or source["origin"] != "snapshot (manifest verified)"
            or source["archive_verified"] is not True
            or source["git_dirty_at_export"] is not False
            or not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in source["file_sha256"].values())
        ):
            raise ValueError(f"Invalid recorded {provider} source provenance")
    if sessions["Qwen"]["metadata"]["source"] != sessions["Gemini"]["metadata"]["source"]:
        raise ValueError("Provider source snapshots differ")
    gpu = sessions["Qwen"]["metadata"]["environment"]["gpu"]
    if not gpu or gpu["cuda_available"] is not True or gpu["default_device_bf16_supported"] is not True:
        raise ValueError("Missing recorded CUDA BF16 evidence")
    return [event for event in events if event["kind"] == "terminal"], sessions


def normalize_attempts(terminals: list[dict], provider: str, method: str, protocol: dict) -> pd.DataFrame:
    rows = []
    for event in terminals:
        if (event["provider"], event["method"]) != (provider, method):
            continue
        result = event["result"]
        ids, docs = result["retrieved_ids"], result["retrieved_documents"]
        if result["requested_model"] != protocol["backbones"][provider]["model"]:
            raise ValueError("Requested model differs from protocol")
        if (
            result["generation_calls"] != 1
            or result["generation_successful_calls"] not in (0, 1)
            or (provider == "Qwen" and result["model_revision"] != protocol["backbones"][provider]["revision"])
        ):
            raise ValueError("Recorded runtime configuration or call count mismatch")
        if method == "B1":
            if ids is not None or docs is not None or result["retrieval_calls"] != 0 or result["retrieval_successful_calls"] != 0:
                raise ValueError("Unexpected B1 retrieval")
        elif result["retrieval_successful_calls"] == 1:
            if (
                result["retrieval_calls"] != 1 or not isinstance(ids, list) or not isinstance(docs, list)
                or len(ids) > protocol["methods"]["B2"]["retrieval_top_k"]
                or ids != [doc["document_id"] for doc in docs]
                or len(ids) != len(set(ids))
                or [doc["rank"] for doc in docs] != list(range(1, len(ids) + 1))
            ):
                raise ValueError("Inconsistent recorded retrieval")
        elif ids is not None or docs is not None:
            raise ValueError("Unobserved retrieval has documents")
        if result["status"] == "ok":
            schema = DirectVerificationResult if method == "B1" else VerificationResult
            parsed = validate_structured_output(result["raw_response"], schema, set(ids) if ids is not None else None)
            if parsed.model_dump() != result["parsed"] or parsed.verdict != result["predicted_verdict"]:
                raise ValueError("Recorded structured prediction mismatch")
        elif result["predicted_verdict"] is not None or result["parsed"] is not None:
            raise ValueError("Failed inference has a prediction")
        rows.append({**result, "record_id": event["record_id"], "attempt_index": event["execution_index"]})
    frame = pd.DataFrame(rows)
    if len(frame) != 30 or set(frame["record_id"]) != set(protocol["pilot_record_ids"]):
        raise ValueError("Incomplete provider/method workload")
    return frame


def paired_correctness(b1: pd.DataFrame, b2: pd.DataFrame) -> dict:
    joined = b1[["record_id", "valid", "correct"]].merge(
        b2[["record_id", "valid", "correct"]], on="record_id", validate="one_to_one",
        suffixes=("_b1", "_b2"), how="outer", indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError("Paired workloads differ")
    def counts(frame):
        left, right = frame["correct_b1"], frame["correct_b2"]
        return {
            "planned": len(frame), "both_correct": int((left & right).sum()),
            "b1_only": int((left & ~right).sum()), "b2_only": int((~left & right).sum()),
            "neither_correct": int((~left & ~right).sum()),
        }
    return {"all_planned": counts(joined), "both_valid": counts(joined[joined["valid_b1"] & joined["valid_b2"]])}


def _compare(actual, expected, path: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Replay structure mismatch: {path}")
        for key in expected:
            _compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Replay structure mismatch: {path}")
        for index, value in enumerate(expected):
            _compare(actual[index], value, f"{path}[{index}]")
    elif isinstance(expected, float):
        if type(actual) not in (int, float) or not isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Replay numeric mismatch: {path}")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Replay value mismatch: {path}")


def _evaluate_method(protocol, gold, attempts, provider, method, provenance):
    selected, resources = resource_metrics.evaluate_resources(attempts)
    aligned, classification = classification_metrics.evaluate_classification(gold, selected)
    _, reliability = reliability_metrics.evaluate_reliability(gold, attempts)
    valid = selected.loc[selected["valid"]]
    latency = {
        (field, scope): resource_metrics.summarize_latency_distribution(frame[field])
        for field in resource_metrics.LATENCY_FIELDS
        for scope, frame in (("all_attempts", attempts), ("selected_valid", valid))
    }
    session_id = provenance["historical_sessions"][0]["session_id"]
    session_level = resource_metrics.evaluate_session_resources(pd.DataFrame([{
        "session_id": session_id, "batch_seconds": None, "model_load_seconds": None,
    }]))
    depth = protocol["methods"][method]["retrieval_top_k"]
    if method == "B2":
        observed = attempts.loc[attempts["retrieval_successful_calls"].eq(1), ["record_id", "retrieved_ids"]]
        ranked, scopes = retrieval_metrics.evaluate_retrieval_observations(
            gold, observed, retrieval_depth=depth, cutoffs=(1, 3, 5),
        )
        _, citations = citation_metrics.evaluate_citations(gold, valid)
        _, diagnostic = diagnostics.diagnose_retrieval_classification(aligned, ranked)
        retrieval = {"applicable": True, "reason": None, "retrieval_depth": depth,
                     "metrics": {scope["scope"]: scope for scope in scopes}}
        citation = {"applicable": True, "reason": None, "metrics": citations}
        diagnostic = {"applicable": True, "reason": None, "metrics": diagnostic}
    else:
        retrieval = citation = diagnostic = {
            "applicable": False, "metrics": None, "reason": "B1 does not retrieve or cite evidence.",
        }
    metadata = {
        key: protocol[key] for key in (
            "dataset_fingerprints", "dataset_id", "dataset_revision", "pilot_fingerprint",
            "pilot_record_ids", "planned_samples", "result_status", "split",
        )
    }
    metadata.update({
        "experiment": protocol["experiment_id"], "method": method, "provider": provider,
        "model_configuration": protocol["backbones"][provider],
        "prompt_sha256": protocol["methods"][method]["prompt_sha256"],
        "retrieval_depth": depth,
        "retrieval_configuration": protocol["retrieval_configuration"] if method == "B2" else None,
    })
    report = reporting.build_evaluation_report(
        metadata=metadata, workload_ids=protocol["pilot_record_ids"], classification=classification,
        retrieval=retrieval, citation=citation, diagnostics=diagnostic, attempt_level=resources,
        latency_distribution=latency, session_level=session_level, reliability=reliability,
        provenance=provenance, limitations=LIMITATIONS + ([GEMINI_LIMITATION] if provider == "Gemini" else []),
    )
    return report, aligned


def replay_matched(root: Path, protocol: dict, gold: pd.DataFrame) -> tuple[dict, dict]:
    """Recompute metrics from verified pilot gold and reject any changed archive."""
    refs = artifact_references(root)
    if protocol != load_protocol(root / PROTOCOL_PATH) or gold["record_id"].tolist() != protocol["pilot_record_ids"]:
        raise ValueError("Replay inputs differ from frozen workload")
    terminals, sessions = read_complete_journal((root / ARTIFACT_DIR / "execution.jsonl").read_bytes(), protocol)
    replay_source = source_info(root, None)
    source_paths = [*sorted((root / "src").rglob("*.py")), root / "scripts/check_reproducibility.py",
                    root / "scripts/evaluate_matched_pilot.py", root / "notebooks/06_evaluation.py"]
    replay_source["file_sha256"] = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()) for path in source_paths
    }
    packages = {name: installed_version(name) for name in PACKAGES}
    reports, paired, contexts = {}, {}, {}
    for provider, session in sessions.items():
        aligned = {}
        for method in ("B1", "B2"):
            name = f"{method.lower()}_{provider.lower()}"
            frozen = json.loads((root / ARTIFACT_DIR / "reports" / f"{name}.json").read_bytes())
            reporting.validate_evaluation_report(frozen, workload_ids=protocol["pilot_record_ids"])
            original_source = {key: value for key, value in session["metadata"]["source"].items() if key != "file_sha256"}
            original_packages = session["metadata"]["environment"]["packages"]
            expected_provenance = {
                "artifacts": refs[:2], "historical_sessions": [session],
                "evaluation_source": original_source, "evaluation_packages": original_packages,
            }
            _compare(frozen["provenance"], expected_provenance, f"{name}.provenance")
            provenance = {
                "artifacts": refs[:2], "historical_sessions": [session],
                "evaluation_source": replay_source, "evaluation_packages": packages,
                "original_evaluation_source": original_source, "original_evaluation_packages": original_packages,
                "evaluation_mode": "matched_offline_replay",
            }
            attempts = normalize_attempts(terminals, provider, method, protocol)
            report, aligned[method] = _evaluate_method(protocol, gold, attempts, provider, method, provenance)
            for section in frozen:
                if section != "provenance":
                    _compare(report[section], frozen[section], f"{name}.{section}")
            reporting.serialize_evaluation_report(report)
            reports[name] = report
            if method == "B2":
                contexts[provider] = dict(zip(attempts["record_id"], attempts["retrieved_documents"], strict=True))
        paired[provider] = paired_correctness(aligned["B1"], aligned["B2"])
    counts = Counter(event["result"]["status"] for event in terminals)
    errors = Counter(str(event["result"]["error_code"]) for event in terminals if event["result"]["status"] != "ok")
    manifest = {
        "manifest_version": "1.0", "experiment_id": protocol["experiment_id"],
        "protocol_sha256": PROTOCOL_SHA256, "execution_source_sha": EXECUTING_SHA,
        "artifacts": refs, "paired_correctness": paired,
        "execution_totals": {
            "events": 242, "sessions": len(sessions), "terminal_tasks": len(terminals),
            "valid": counts["ok"], "correct": sum(r["classification"]["correct_predictions"] for r in reports.values()),
            "failures": len(terminals) - counts["ok"], "status_counts": dict(counts), "error_codes": dict(errors),
            "generation_calls": sum(e["result"]["generation_calls"] for e in terminals),
            "retrieval_calls": sum(e["result"]["retrieval_calls"] for e in terminals),
            "b2_identical_contexts": sum(
                contexts["Qwen"][key] is not None and contexts["Qwen"][key] == contexts["Gemini"][key]
                for key in protocol["pilot_record_ids"]
            ),
        },
        "limitations": LIMITATIONS + [GEMINI_LIMITATION],
    }
    return reports, manifest


def freeze_manifest(path: Path, manifest: dict, *, write: bool = False) -> None:
    content = canonical_bytes(manifest)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError("Frozen matched manifest differs from replay")
    elif write:
        with path.open("xb") as output:
            output.write(content)
    else:
        raise FileNotFoundError(path)
