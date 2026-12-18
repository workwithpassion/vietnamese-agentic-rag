"""Offline replay contracts exercised against the frozen Molab journal."""

import json
from pathlib import Path

import pandas as pd
import pytest

from evaluation import matched, resource_metrics, retrieval_metrics
from verification.matched_protocol import canonical_bytes, load_protocol, sha256

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def protocol():
    return load_protocol(ROOT / matched.PROTOCOL_PATH)


@pytest.fixture
def journal():
    return (ROOT / matched.ARTIFACT_DIR / "execution.jsonl").read_bytes()


def encode(event):
    return canonical_bytes({"event": event, "sha256": sha256(canonical_bytes(event))}) + b"\n"


def test_complete_frozen_journal_and_artifacts(journal, protocol):
    assert len(matched.artifact_references(ROOT)) == 6
    terminals, sessions = matched.read_complete_journal(journal, protocol)
    assert len(terminals) == 120
    assert list(sessions) == ["Qwen", "Gemini"]
    assert [event["execution_index"] for event in terminals] == list(range(1, 121))
    assert len({(event["provider"], event["method"], event["record_id"]) for event in terminals}) == 120
    assert sum(event["result"]["status"] == "ok" for event in terminals) == 86


@pytest.mark.parametrize("defect", ["missing", "truncated", "checksum", "order", "protocol", "config", "source"])
def test_journal_rejections(journal, protocol, defect):
    lines = journal.splitlines(keepends=True)
    if defect == "missing":
        lines = lines[:-2]
    elif defect == "truncated":
        lines[-1] = lines[-1][:-1]
    elif defect == "checksum":
        row = json.loads(lines[1])
        row["sha256"] = "0" * 64
        lines[1] = canonical_bytes(row) + b"\n"
    elif defect == "order":
        lines[1], lines[3] = lines[3], lines[1]
    elif defect == "protocol":
        event = json.loads(lines[1])["event"]
        event["protocol_sha256"] = "0" * 64
        lines[1] = encode(event)
    else:
        event = json.loads(lines[0])["event"]
        if defect == "config":
            event["configuration"]["seed"] = 99
        else:
            event["metadata"]["source"]["sha"] = "0" * 40
        lines[0] = encode(event)
    with pytest.raises(ValueError):
        matched.read_complete_journal(b"".join(lines), protocol)


def test_wrong_raw_hash_rejected(workspace_tmp_path):
    for name in matched.FROZEN_FILES:
        relative = matched.ARTIFACT_DIR / name
        copy = workspace_tmp_path / relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes((ROOT / relative).read_bytes())
    matched.artifact_references(workspace_tmp_path)
    path = workspace_tmp_path / matched.ARTIFACT_DIR / "execution.jsonl"
    path.write_bytes(path.read_bytes()[:-1] + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        matched.artifact_references(workspace_tmp_path)


def test_failed_generation_retains_retrieval_and_missing_tokens(journal, protocol):
    terminals, _ = matched.read_complete_journal(journal, protocol)
    frame = matched.normalize_attempts(terminals, "Gemini", "B2", protocol)
    failed = frame.loc[frame["status"].ne("ok")]
    assert len(failed) == 15
    assert failed["retrieval_successful_calls"].eq(1).all()
    assert failed["retrieved_ids"].map(len).eq(5).all()
    assert failed["total_tokens"].isna().all()
    gold = pd.DataFrame({
        "record_id": protocol["pilot_record_ids"], "verdict": ["SUPPORTED"] * 30,
        "source_document_id": [None] * 30,
    })
    _, scopes = retrieval_metrics.evaluate_retrieval_observations(
        gold, frame.loc[frame["retrieval_successful_calls"].eq(1)],
        retrieval_depth=5, cutoffs=(1, 3, 5),
    )
    assert scopes[0]["num_samples"] == 30
    _, summary = resource_metrics.evaluate_resources(frame)
    assert summary["total_tokens"]["missing_count"] == 15
    assert summary["total_tokens"]["recorded_total"] == 10695


def test_paired_correctness_includes_unresolved_and_both_valid():
    a = pd.DataFrame({"record_id": list("abcde"), "valid": [True, True, False, True, True],
                      "correct": [True, True, False, False, False]})
    b = pd.DataFrame({"record_id": list("abcde"), "valid": [True, False, True, True, True],
                      "correct": [True, False, True, True, False]})
    paired = matched.paired_correctness(a, b.iloc[::-1])
    assert paired["all_planned"] == {
        "planned": 5, "both_correct": 1, "b1_only": 1, "b2_only": 2, "neither_correct": 1,
    }
    assert paired["both_valid"] == {
        "planned": 3, "both_correct": 1, "b1_only": 0, "b2_only": 1, "neither_correct": 1,
    }
    with pytest.raises(ValueError, match="workloads differ"):
        matched.paired_correctness(a, b.iloc[:-1])


def test_deterministic_manifest_and_write_once(workspace_tmp_path):
    manifest = json.loads((ROOT / matched.ARTIFACT_DIR / "manifest.json").read_bytes())
    path = workspace_tmp_path / "manifest.json"
    with pytest.raises(FileNotFoundError):
        matched.freeze_manifest(path, manifest)
    matched.freeze_manifest(path, manifest, write=True)
    before = path.read_bytes()
    assert before == canonical_bytes(manifest)
    matched.freeze_manifest(path, dict(reversed(list(manifest.items()))), write=True)
    with pytest.raises(ValueError, match="manifest differs"):
        matched.freeze_manifest(path, {**manifest, "manifest_version": "other"}, write=True)
    assert path.read_bytes() == before
