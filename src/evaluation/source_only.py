"""Evaluate a completed source-only diagnostic against official pilot gold."""

import io
import json
import os
from pathlib import Path

import pandas as pd

from evaluation import (
    classification_metrics,
    reliability_metrics,
    reporting,
    resource_metrics,
)
from evaluation.matched import (
    normalize_attempts,
    paired_correctness,
    read_complete_journal,
)
from scripts.check_reproducibility import PACKAGES, installed_version, source_info
from verification.matched_protocol import PROTOCOL_PATH, canonical_bytes, sha256
from verification.matched_runner import _locked
from verification.source_only_protocol import (
    ARTIFACT_DIR,
    CANDIDATE_SHA256,
    FROZEN_NAME,
    require_frozen,
    verify_parent,
)
from verification.source_only_runner import read_journal

LIMITATIONS = [
    "Source-only diagnostic on 30 selected development claims; dataset-associated source chosen in advance.",
    "Not an end-to-end method or an upper bound; context length, distractors and source sufficiency differ.",
    "Paired comparison is observational and does not isolate retrieval causally.",
    "Neutral E1 citation checks establish structural validity only; no source-recovery or retrieval ranking metrics.",
    "Human review of selected cases is separate from frozen official gold; missing resource measurements remain null.",
]


def _reference(root: Path, path: Path, raw: bytes) -> dict:
    return {"path": path.relative_to(root).as_posix(), "size_bytes": len(raw),
            "sha256": sha256(raw), "hash_kind": "raw_file_sha256"}


def evaluate_source_only(root: Path, protocol: dict, tasks: list[dict], gold: pd.DataFrame) -> tuple[dict, dict]:
    """Evaluate a complete validated journal using gold from prepare_candidate.

    The caller must verify the pinned dataset and fingerprints through
    prepare_candidate. This evaluator checks gold order, which alone cannot
    authenticate arbitrary supplied gold labels.
    """
    directory = root / ARTIFACT_DIR
    frozen = require_frozen(directory, protocol, CANDIDATE_SHA256)
    raw = (directory / "execution.jsonl").read_bytes()
    sessions, terminals = read_journal(io.BytesIO(raw), protocol, tasks)
    if len(terminals) != 30:
        raise ValueError("Source-only journal is incomplete")
    if gold["record_id"].tolist() != protocol["pilot_record_ids"]:
        raise ValueError("Source-only evaluation requires frozen pilot gold order")
    attempts = pd.DataFrame([
        {**event["result"], "record_id": event["record_id"], "attempt_index": event["execution_index"]}
        for event in terminals
    ])
    selected, resources = resource_metrics.evaluate_resources(attempts)
    aligned, classification = classification_metrics.evaluate_classification(gold, selected)
    _, reliability = reliability_metrics.evaluate_reliability(gold, attempts)
    valid = selected.loc[selected["valid"]]
    distributions = {
        (field, scope): resource_metrics.summarize_latency_distribution(frame[field])
        for field in resource_metrics.LATENCY_FIELDS
        for scope, frame in (("all_attempts", attempts), ("selected_valid", valid))
    }
    session_resources = resource_metrics.evaluate_session_resources(pd.DataFrame([
        {"session_id": session["session_id"], "batch_seconds": None,
         "model_load_seconds": session["metadata"].get("model_loading_seconds")} for session in sessions
    ]))

    parent = verify_parent(root)
    parent_dir = root / PROTOCOL_PATH.parent
    parent_raw = (parent_dir / "execution.jsonl").read_bytes()
    parent_report_raw = (parent_dir / "reports/b2_qwen.json").read_bytes()
    parent_terminals, _ = read_complete_journal(parent_raw, parent)
    parent_attempts = normalize_attempts(parent_terminals, "Qwen", "B2", parent)
    baseline_aligned, baseline_classification = classification_metrics.evaluate_classification(
        gold, classification_metrics.select_first_valid(parent_attempts),
    )
    if baseline_classification != json.loads(parent_report_raw)["classification"]:
        raise ValueError("Recorded Qwen B2 classification differs from replay")
    pairs = paired_correctness(aligned, baseline_aligned)
    paired = {
        scope: {
            "planned": counts["planned"], "both_correct": counts["both_correct"],
            "source_only_correct_only": counts["b1_only"], "recorded_b2_correct_only": counts["b2_only"],
            "neither_correct": counts["neither_correct"],
        }
        for scope, counts in pairs.items()
    }
    refs = [
        _reference(root, directory / FROZEN_NAME, frozen),
        _reference(root, directory / "execution.jsonl", raw),
        _reference(root, root / PROTOCOL_PATH, (root / PROTOCOL_PATH).read_bytes()),
        _reference(root, parent_dir / "execution.jsonl", parent_raw),
        _reference(root, parent_dir / "reports/b2_qwen.json", parent_report_raw),
    ]
    source = source_info(root, None)
    files = [*sorted((root / "src").rglob("*.py")), root / "scripts/evaluate_source_only_pilot.py"]
    source["file_sha256"] = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()) for path in files
    }
    metadata = {
        key: protocol[key] for key in ("dataset_id", "dataset_revision", "dataset_fingerprints", "split",
                                     "pilot_record_ids", "pilot_fingerprint", "prompt_sha256",
                                     "planned_samples", "result_status")
    }
    metadata.update({"experiment": protocol["experiment_id"], "method": "source_only",
                     "provider": "Qwen", "model_configuration": protocol["backbone"],
                     "retrieval_depth": None, "retrieval_configuration": None})
    not_applicable = {"applicable": False, "metrics": None, "reason": "Source-only provided evidence; no retrieval."}
    report = reporting.build_evaluation_report(
        metadata=metadata, workload_ids=protocol["pilot_record_ids"], classification=classification,
        retrieval=not_applicable, citation={"applicable": False, "metrics": None,
                                           "reason": "Neutral E1 contract reported separately; no source-recovery citation metrics."},
        diagnostics=not_applicable, attempt_level=resources, latency_distribution=distributions,
        session_level=session_resources, reliability=reliability,
        provenance={"artifacts": refs, "historical_sessions": sessions, "evaluation_source": source,
                    "evaluation_packages": {name: installed_version(name) for name in PACKAGES},
                    "evaluation_mode": "source_only_offline"}, limitations=LIMITATIONS,
    )
    # Journal read already revalidated every successful raw response against E1.
    bundle = {
        "schema_version": "1.0", "evaluation_report": report,
        "provided_evidence_contract": {"allowed_evidence_ids": ["E1"], "checked_valid_predictions": len(valid),
                                       "structurally_valid_predictions": len(valid),
                                       "source_recovery_applicable": False},
        "recorded_qwen_b2_classification": baseline_classification, "paired_correctness": paired,
    }
    encoded = canonical_bytes(bundle)
    manifest = {"manifest_version": "1.0", "experiment_id": protocol["experiment_id"],
                "protocol_sha256": CANDIDATE_SHA256, "artifacts": refs,
                "report": {"filename": "report.json", "size_bytes": len(encoded), "sha256": sha256(encoded)},
                "paired_correctness": paired, "limitations": LIMITATIONS}
    return bundle, manifest


def write_evaluation(directory: Path, bundle: dict, manifest: dict) -> None:
    """Explicit write of a new report and manifest; never overwrite existing evidence."""
    raw = canonical_bytes(bundle)
    if manifest["report"] != {"filename": "report.json", "size_bytes": len(raw), "sha256": sha256(raw)}:
        raise ValueError("Source-only report manifest mismatch")
    with _locked(directory):
        if any((directory / name).exists() for name in ("report.json", "manifest.json")):
            raise FileExistsError("Source-only evaluation already exists; preserve and audit existing files")
        for name, content in (("report.json", raw), ("manifest.json", canonical_bytes(manifest))):
            with (directory / name).open("xb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
