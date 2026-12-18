"""Verify the exact source-only diagnostic candidate without calling a model."""

import json
import os
from pathlib import Path

from evaluation.matched import artifact_references
from evaluation.reporting import validate_evaluation_report
from scripts.check_reproducibility import fingerprint
from verification.matched_protocol import (
    DOCUMENT_COLUMNS,
    GOLD_COLUMNS,
    PROTOCOL_PATH,
    canonical_bytes,
    load_protocol,
    select_pilot,
    sha256,
    validate_protocol,
    verify_dataset,
    verify_pilot,
)
from verification.naive_rag import (
    B2_PROMPT_VERSION,
    build_prompt_inputs,
    prompt_fingerprint,
)

ARTIFACT_DIR = Path("experiments/results/error_analysis/source_only_dev_pilot_v1")
CANDIDATE_NAME = "protocol_candidate.json"
FROZEN_NAME = "protocol.json"
CANDIDATE_SHA256 = "2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a"
CANDIDATE_SIZE = 2751
MAPPING_SHA256 = "416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1"
PAYLOAD_SHA256 = "c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3"
PARENT_MANIFEST_SHA256 = "7988770b541abba288d1d8cbe7afb17efa53f7df89136cf2601382e7d2b514cc"


def verify_parent(root: Path) -> dict:
    parent = load_protocol(root / PROTOCOL_PATH)
    refs = artifact_references(root)
    parent_dir = root / PROTOCOL_PATH.parent
    raw = (parent_dir / "manifest.json").read_bytes()
    if sha256(raw) != PARENT_MANIFEST_SHA256 or json.loads(raw)["artifacts"] != refs:
        raise ValueError("Parent matched manifest mismatch")
    report = json.loads((parent_dir / "reports/b2_qwen.json").read_bytes())
    validate_evaluation_report(report, workload_ids=parent["pilot_record_ids"])
    if report["provenance"]["artifacts"] != refs[:2]:
        raise ValueError("Parent Qwen B2 artifact references differ")
    return parent


def validate_candidate(protocol: dict) -> bytes:
    raw = canonical_bytes(protocol)
    if len(raw) != CANDIDATE_SIZE or sha256(raw) != CANDIDATE_SHA256:
        raise ValueError("Source-only candidate fingerprint mismatch")
    if (protocol["prompt_version"], protocol["prompt_sha256"]) != (B2_PROMPT_VERSION, prompt_fingerprint()):
        raise ValueError("Source-only B2 prompt mismatch")
    return raw


def validate_tasks(protocol: dict, tasks: list[dict]) -> None:
    validate_candidate(protocol)
    if sha256(canonical_bytes(tasks)) != PAYLOAD_SHA256:
        raise ValueError("Source-only task payload fingerprint mismatch")
    if len(tasks) != 30:
        raise ValueError("Expected exactly 30 source-only tasks")
    for index, (task, record_id) in enumerate(zip(tasks, protocol["pilot_record_ids"], strict=True), 1):
        if (
            set(task) != {"execution_index", "attempt_index", "record_id", "user_prompt", "allowed_evidence_ids"}
            or task["execution_index"] != index or task["attempt_index"] != 1
            or task["record_id"] != record_id or task["allowed_evidence_ids"] != ["E1"]
        ):
            raise ValueError("Invalid source-only task identity")
        prompt = json.loads(task["user_prompt"])
        if (
            set(prompt) != {"claim", "evidence"}
            or not isinstance(prompt["claim"], str) or not prompt["claim"].strip()
            or not isinstance(prompt["evidence"], list) or len(prompt["evidence"]) != 1
        ):
            raise ValueError("Invalid source-only prompt")
        doc = prompt["evidence"][0]
        if (set(doc) != {"document_id", "text"} or doc["document_id"] != "E1"
                or not isinstance(doc["text"], str) or not doc["text"].strip()):
            raise ValueError("Invalid neutral evidence")


def build_candidate(root: Path, parent: dict, pilot_inputs, pilot_gold, documents) -> tuple[dict, list[dict]]:
    """Build E9 from previously verified data, never from the saved candidate fields."""
    validate_protocol(parent)
    if verify_parent(root) != parent:
        raise ValueError("Parent protocol mismatch")
    verify_pilot(pilot_inputs, parent)
    ids = parent["pilot_record_ids"]
    if (
        tuple(pilot_gold.columns) != GOLD_COLUMNS or pilot_gold["record_id"].tolist() != ids
        or tuple(documents.columns) != DOCUMENT_COLUMNS or not documents["document_id"].is_unique
        or fingerprint(documents, DOCUMENT_COLUMNS) != parent["dataset_fingerprints"]["retrieval_documents"]
    ):
        raise ValueError("Source-only gold or corpus differs from verified workload")
    claims = pilot_inputs.set_index("record_id")["claim"].to_dict()
    source_ids = pilot_gold.set_index("record_id")["source_document_id"].to_dict()
    corpus = documents.set_index("document_id")["text"].to_dict()
    tasks = []
    source_mapping = []
    for index, record_id in enumerate(ids, 1):
        source_id = source_ids[record_id]
        if not isinstance(source_id, str) or source_id not in corpus:
            raise ValueError("Source-only evidence unavailable")
        text = corpus[source_id]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Source-only evidence is empty")
        prompt, allowed = build_prompt_inputs(claims[record_id], [{"document_id": "E1", "text": text}])
        if json.loads(prompt) != {"claim": claims[record_id], "evidence": [{"document_id": "E1", "text": text}]}:
            raise ValueError("Source-only prompt leaked metadata")
        tasks.append({"execution_index": index, "attempt_index": 1, "record_id": record_id,
                      "user_prompt": prompt, "allowed_evidence_ids": sorted(allowed)})
        source_mapping.append({"record_id": record_id, "source_document_id": source_id})
    mapping_digest = sha256(canonical_bytes(source_mapping))
    payload_digest = sha256(canonical_bytes(tasks))
    if (mapping_digest, payload_digest) != (MAPPING_SHA256, PAYLOAD_SHA256):
        raise ValueError("Source mapping or task payload does not match E9")
    parent_dir = root / PROTOCOL_PATH.parent
    protocol = {
        "protocol_version": "1.0",
        "experiment_id": "source_only_dev_pilot_v1",
        "result_status": "preliminary_diagnostic_only",
        "parent_experiment_id": parent["experiment_id"],
        "parent_protocol_sha256": sha256(canonical_bytes(parent)),
        "parent_execution_sha256": sha256((parent_dir / "execution.jsonl").read_bytes()),
        "parent_qwen_b2_report_sha256": sha256((parent_dir / "reports/b2_qwen.json").read_bytes()),
        "dataset_id": parent["dataset_id"],
        "dataset_revision": parent["dataset_revision"],
        "dataset_fingerprints": dict(parent["dataset_fingerprints"]),
        "split": "dev",
        "pilot_fingerprint": parent["pilot_fingerprint"],
        "pilot_record_ids": list(ids),
        "planned_samples": len(tasks),
        "source_mapping_sha256": mapping_digest,
        "task_payload_sha256": payload_digest,
        "backbone": dict(parent["backbones"]["Qwen"]),
        "prompt_version": B2_PROMPT_VERSION,
        "prompt_sha256": prompt_fingerprint(),
        "evidence_policy": {
            "selection": "dataset_associated_train_corpus_source_text",
            "documents_per_claim": 1, "prompt_evidence_id": "E1",
            "gold_verdict_in_prompt": False, "gold_source_id_in_prompt": False,
            "pair_id_in_prompt": False, "retrieval_enabled": False,
        },
        "execution_policy": {
            "claim_order": "frozen_pilot_order", "max_attempts_per_record": 1,
            "automatic_retry": False, "preserve_failed_attempts": True,
            "failure_is_nei": False, "stop_on_unmatched_started_task": True,
            "explicit_authorization_required": True,
        },
        "evaluation_policy": {
            "comparison": "paired_by_record_id_with_recorded_qwen_b2",
            "primary_accuracy": "correct_over_planned",
            "secondary_metrics": [
                "valid_only_accuracy", "valid_only_macro_f1", "paired_all_planned",
                "paired_both_valid", "resources", "reliability",
            ],
            "human_context_review": "separate_selected_cases_not_benchmark",
        },
    }
    validate_tasks(protocol, tasks)
    check_candidate_file(root / ARTIFACT_DIR, protocol)
    return protocol, tasks


def prepare_candidate(root: Path, raw_dataset):
    parent = verify_parent(root)
    inputs, gold, documents = verify_dataset(parent, raw_dataset)
    pilot_gold = select_pilot(gold, parent)
    protocol, tasks = build_candidate(root, parent, select_pilot(inputs, parent), pilot_gold, documents)
    return protocol, tasks, pilot_gold


def check_candidate_file(directory: Path, protocol: dict) -> bytes:
    raw = validate_candidate(protocol)
    if (directory / CANDIDATE_NAME).read_bytes() != raw:
        raise ValueError("Saved candidate bytes differ from independently reconstructed E9")
    return raw


def require_frozen(directory: Path, protocol: dict, expected_sha256: str) -> bytes:
    if expected_sha256 != CANDIDATE_SHA256:
        raise ValueError("Exact approved protocol fingerprint required")
    raw = check_candidate_file(directory, protocol)
    if (directory / FROZEN_NAME).read_bytes() != raw:
        raise ValueError("Frozen source-only protocol differs from candidate")
    return raw


def freeze_candidate(directory: Path, protocol: dict, tasks: list[dict], expected_sha256: str, *, approved: bool) -> None:
    """An explicit, separate researcher-approved action; never called by check or execute."""
    if approved is not True or expected_sha256 != CANDIDATE_SHA256:
        raise ValueError("Explicit approval and exact candidate SHA-256 required")
    validate_tasks(protocol, tasks)
    raw = check_candidate_file(directory, protocol)
    with (directory / FROZEN_NAME).open("xb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
