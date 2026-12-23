"""Read-only case review after a complete source-only diagnostic."""

import io
import json
from pathlib import Path

import pandas as pd

from evaluation.classification_metrics import evaluate_classification
from evaluation.matched import normalize_attempts, read_complete_journal
from evaluation.source_only import evaluate_source_only
from verification.matched_protocol import PROTOCOL_PATH, sha256
from verification.source_only_protocol import ARTIFACT_DIR, verify_parent
from verification.source_only_runner import read_journal


def completed_review(root: Path, protocol: dict, tasks: list[dict], gold: pd.DataFrame):
    """Replay complete validated evidence, then align the paired 30 cases.

    Caller must use independently verified candidate tasks and gold. No writes,
    model calls, retrieval, semantic error attribution or gold-label changes.
    """
    bundle, replay_manifest = evaluate_source_only(root, protocol, tasks, gold)
    directory = root / ARTIFACT_DIR
    _, events = read_journal(io.BytesIO((directory / "execution.jsonl").read_bytes()), protocol, tasks)
    parent = verify_parent(root)
    parent_events, _ = read_complete_journal((root / PROTOCOL_PATH.parent / "execution.jsonl").read_bytes(), parent)
    b2 = normalize_attempts(parent_events, "Qwen", "B2", parent)
    source = pd.DataFrame([{"record_id": e["record_id"], **e["result"]} for e in events])
    comparisons = gold[["record_id", "verdict", "source_document_id"]].reset_index(drop=True).copy()
    for name, attempts in (("b2", b2), ("source_only", source)):
        aligned, _ = evaluate_classification(gold, attempts)
        extra = attempts.set_index("record_id")
        comparisons[name + "_status"] = aligned["status"]
        comparisons[name + "_verdict"] = aligned["predicted_verdict"]
        comparisons[name + "_correct"] = aligned["correct"]
        comparisons[name + "_outcome"] = [
            "correct" if c else "valid_wrong" if v else "failure"
            for c, v in zip(aligned["correct"], aligned["valid"], strict=True)
        ]
        comparisons[name + "_explanation"] = [
            (extra.loc[k, "parsed"] or {}).get("explanation") for k in comparisons["record_id"]
        ]
    b2_index = b2.set_index("record_id")
    comparisons["source_rank_in_b2"] = pd.array([
        (ids.index(k) + 1 if ids is not None and k in ids else None)
        for k, ids in zip(comparisons["source_document_id"],
                          (b2_index.loc[k, "retrieved_ids"] for k in comparisons["record_id"]), strict=True)
    ], dtype="Int64")
    comparisons["claim"] = [json.loads(t["user_prompt"])["claim"] for t in tasks]
    comparisons["source_text"] = [json.loads(t["user_prompt"])["evidence"][0]["text"] for t in tasks]
    comparisons["b2_context"] = [b2_index.loc[k, "retrieved_documents"] for k in comparisons["record_id"]]

    # Saved reports, if supplied, must be byte-authenticated and agree with
    # replay. Their evaluation environment is historical, not reconstructed.
    report_path, manifest_path = directory / "report.json", directory / "manifest.json"
    if report_path.exists() != manifest_path.exists():
        raise ValueError("Source-only report/manifest pair is incomplete")
    if report_path.exists():
        raw = report_path.read_bytes()
        saved = json.loads(raw)
        manifest = json.loads(manifest_path.read_bytes())
        if manifest["report"] != {"filename": "report.json", "size_bytes": len(raw), "sha256": sha256(raw)}:
            raise ValueError("Source-only stored report fingerprint mismatch")
        for key in ("experiment_id", "protocol_sha256", "artifacts", "paired_correctness", "limitations"):
            if manifest[key] != replay_manifest[key]:
                raise ValueError(f"Source-only stored manifest mismatch: {key}")
        for key in ("paired_correctness", "provided_evidence_contract", "recorded_qwen_b2_classification"):
            if saved[key] != bundle[key]:
                raise ValueError(f"Source-only stored report mismatch: {key}")
        for key in ("classification", "reliability", "resources"):
            if saved["evaluation_report"][key] != bundle["evaluation_report"][key]:
                raise ValueError(f"Source-only stored evaluation mismatch: {key}")
    return bundle, comparisons
