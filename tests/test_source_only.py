"""Source-only infrastructure tests. Cached data only; fake generation only."""

import io
import json
import os
import shutil
import socket
from pathlib import Path
from unittest.mock import Mock

import pytest

from evaluation import source_only as evaluation
from evaluation.dataset import load_viwikifc
from evaluation.matched import ARTIFACT_DIR as PARENT_DIR
from evaluation.matched import FROZEN_FILES
from llm import InferenceResult, LLMClient, VerificationResult
from scripts import run_source_only_pilot
from verification import source_only_protocol as candidate
from verification import source_only_runner as runner
from verification.matched_protocol import canonical_bytes, sha256
from verification.matched_runner import _locked
from verification.naive_rag import B2_SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]


def blocked(*args, **kwargs):
    raise AssertionError("Network is forbidden")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


@pytest.fixture(scope="module")
def prepared():
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("HF_DATASETS_OFFLINE") != "1":
        pytest.skip("Set both offline flags before importing datasets to run pinned cache tests")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", blocked)
        patch.setattr(socket.socket, "connect_ex", blocked)
        patch.setattr(socket, "create_connection", blocked)
        # Cache absence is an explicit failure when offline verification is requested.
        return candidate.prepare_candidate(ROOT, load_viwikifc())


class FakeQwen(LLMClient):
    provider = "qwen"

    def __init__(self, protocol, tasks):
        self.config = dict(protocol["backbone"])
        self.tasks = tasks
        self.calls = []

    def configuration(self):
        return self.config

    def generate_structured(self, user_prompt, schema, *, system_prompt, allowed_evidence_ids):
        expected = self.tasks[len(self.calls)]
        assert user_prompt == expected["user_prompt"]
        assert schema is VerificationResult
        assert system_prompt == B2_SYSTEM_PROMPT
        assert allowed_evidence_ids == {"E1"}
        return super().generate_structured(user_prompt, schema, system_prompt=system_prompt,
                                           allowed_evidence_ids=allowed_evidence_ids)

    def _generate(self, user_prompt, system_prompt, schema):
        self.calls.append(user_prompt)
        number = len(self.calls)
        if number == 3:
            return InferenceResult("qwen", self.config["model"], "error", error_type="FakeFailure")
        text = '{"verdict":"NEI","explanation":"fake","evidence_ids":[]}'
        if number == 2:
            text = "{"
        if number == 4:
            text = '{"verdict":"SUPPORTED","explanation":"fake","evidence_ids":["S1234"]}'
        return InferenceResult("qwen", self.config["model"], "ok", raw_response=text,
                               actual_model=self.config["model"], model_revision=self.config["revision"], output_tokens=5)


@pytest.fixture
def run(prepared, workspace_tmp_path):
    protocol, tasks, gold = prepared
    directory = workspace_tmp_path / candidate.ARTIFACT_DIR
    directory.mkdir(parents=True)
    (directory / candidate.CANDIDATE_NAME).write_bytes(canonical_bytes(protocol))
    candidate.freeze_candidate(directory, protocol, tasks, candidate.CANDIDATE_SHA256, approved=True)
    client = FakeQwen(protocol, tasks)
    factory = Mock(return_value=client)
    metadata = {"source": {"file_sha256": {"src/run.py": "a" * 64}, "origin": "git", "sha": "b" * 40},
                "environment": {"python": "fake", "platform": "fake", "packages": {"torch": "fake"}, "gpu": None},
                "model_loading_seconds": None}
    prepare = Mock(return_value=metadata)

    def execute(authorized=True, expected=candidate.CANDIDATE_SHA256, payload=tasks):
        return runner.run_source_only(protocol, payload, directory, expected_sha256=expected,
                                      authorized=authorized, client_factory=factory, prepare_session=prepare)

    return {"protocol": protocol, "tasks": tasks, "gold": gold, "directory": directory,
            "client": client, "factory": factory, "prepare": prepare, "execute": execute,
            "journal": directory / "execution.jsonl", "root": workspace_tmp_path, "metadata": metadata}


def test_cached_candidate_fingerprints_and_prompt_isolation(prepared):
    protocol, tasks, gold = prepared
    assert protocol["source_mapping_sha256"] == candidate.MAPPING_SHA256
    assert sha256(canonical_bytes(tasks)) == candidate.PAYLOAD_SHA256
    assert sha256(canonical_bytes(protocol)) == candidate.CANDIDATE_SHA256
    assert len(canonical_bytes(protocol)) == candidate.CANDIDATE_SIZE
    assert gold["record_id"].tolist() == [task["record_id"] for task in tasks]
    for task in tasks:
        prompt = json.loads(task["user_prompt"])
        assert set(prompt) == {"claim", "evidence"}
        assert len(prompt["evidence"]) == 1
        assert set(prompt["evidence"][0]) == {"document_id", "text"}
        assert prompt["evidence"][0]["document_id"] == "E1"
    mapping = gold[["record_id", "source_document_id"]].to_dict("records")
    assert sha256(canonical_bytes(mapping)) == candidate.MAPPING_SHA256


def test_freeze_requires_approval_exact_hash_and_exclusivity(prepared, workspace_tmp_path):
    protocol, tasks, _ = prepared
    path = workspace_tmp_path
    raw = canonical_bytes(protocol)
    (path / candidate.CANDIDATE_NAME).write_bytes(raw)
    with pytest.raises(ValueError, match="approval"):
        candidate.freeze_candidate(path, protocol, tasks, candidate.CANDIDATE_SHA256, approved=False)
    with pytest.raises(ValueError, match="approval"):
        candidate.freeze_candidate(path, protocol, tasks, "0" * 64, approved=True)
    (path / candidate.CANDIDATE_NAME).write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="candidate bytes"):
        candidate.freeze_candidate(path, protocol, tasks, candidate.CANDIDATE_SHA256, approved=True)
    assert not (path / candidate.FROZEN_NAME).exists()
    (path / candidate.CANDIDATE_NAME).write_bytes(raw)
    candidate.freeze_candidate(path, protocol, tasks, candidate.CANDIDATE_SHA256, approved=True)
    with pytest.raises(FileExistsError):
        candidate.freeze_candidate(path, protocol, tasks, candidate.CANDIDATE_SHA256, approved=True)
    assert (path / candidate.FROZEN_NAME).read_bytes() == raw


def test_execution_guards_before_client(run):
    with pytest.raises(ValueError, match="authorization"):
        run["execute"](authorized=False)
    with pytest.raises(ValueError, match="fingerprint"):
        run["execute"](expected="0" * 64)
    tampered = list(run["tasks"])
    tampered[0] = dict(tampered[0], user_prompt='{"claim":"x","gold_verdict":"NEI"}')
    with pytest.raises(ValueError, match="payload fingerprint"):
        run["execute"](payload=tampered)
    (run["directory"] / candidate.FROZEN_NAME).unlink()
    with pytest.raises(FileNotFoundError):
        run["execute"]()
    run["factory"].assert_not_called()
    run["prepare"].assert_not_called()


def test_complete_journal_and_failure_preservation(run):
    assert run["execute"]() == 30
    assert run["execute"]() == 0
    run["factory"].assert_called_once()
    run["prepare"].assert_called_once()
    assert len(run["client"].calls) == 30
    sessions, terminals = runner.read_journal(io.BytesIO(run["journal"].read_bytes()), run["protocol"], run["tasks"])
    assert len(sessions) == 1 and len(terminals) == 30
    results = [event["result"] for event in terminals]
    assert [result["status"] for result in results[:4]] == ["ok", "invalid_output", "error", "invalid_output"]
    assert all(result["predicted_verdict"] is None for result in results[1:4])
    assert results[1]["raw_response"] == "{" and results[2]["total_tokens"] is None
    assert results[2]["actual_model"] is results[2]["model_revision"] is None
    assert all(
        result["actual_model"] == run["protocol"]["backbone"]["model"]
        and result["model_revision"] == run["protocol"]["backbone"]["revision"]
        for result in results if result["status"] != "error"
    )
    assert all(result["generation_calls"] == 1 and result["retrieval_calls"] == 0 for result in results)
    assert all(result["provided_evidence_ids"] == ["E1"] and "retrieved_ids" not in result for result in results)
    assert [event["record_id"] for event in terminals] == run["protocol"]["pilot_record_ids"]


@pytest.fixture
def paused(run, monkeypatch):
    append = runner._append

    def stop_before_fourth(journal, event):
        if event["kind"] == "started" and event["execution_index"] == 4:
            raise KeyboardInterrupt
        append(journal, event)
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_append", stop_before_fourth)
        with pytest.raises(KeyboardInterrupt):
            run["execute"]()
    return run


def test_resume_never_started_skips_failures(paused):
    assert paused["execute"]() == 27
    assert len(paused["client"].calls) == 30


@pytest.mark.parametrize("change", ["config", "source", "source_identity", "runtime"])
def test_resume_rejects_drift(paused, change):
    before = paused["journal"].read_bytes()
    if change == "config":
        paused["client"].config["seed"] = 9
    elif change == "source":
        paused["metadata"]["source"]["file_sha256"]["src/run.py"] = "b" * 64
    elif change == "source_identity":
        paused["metadata"]["source"]["sha"] = "c" * 40
    else:
        paused["metadata"]["environment"]["packages"]["torch"] = "different"
    with pytest.raises(ValueError, match="differs"):
        paused["execute"]()
    assert paused["journal"].read_bytes() == before
    assert len(paused["client"].calls) == 3


def test_ambiguous_start_blocks_resume(run, monkeypatch):
    monkeypatch.setattr(run["client"], "generate_structured", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        run["execute"]()
    with pytest.raises(RuntimeError, match="Ambiguous"):
        run["execute"]()
    run["client"].generate_structured.assert_called_once()


@pytest.mark.parametrize("defect", ["truncated", "checksum", "duplicate", "order", "protocol", "payload"])
def test_journal_rejects_corruption(paused, defect):
    lines = paused["journal"].read_bytes().splitlines(keepends=True)
    if defect == "truncated":
        lines[-1] = lines[-1][:-1]
    elif defect == "checksum":
        lines[-1] = lines[-1].replace(b'"sha256":"', b'"sha256":"f', 1)
    elif defect == "duplicate":
        lines.append(lines[-1])
    elif defect == "order":
        lines[1], lines[3] = lines[3], lines[1]
    else:
        row = json.loads(lines[1])
        field = "protocol_sha256" if defect == "protocol" else "task_sha256"
        row["event"][field] = "0" * 64
        row["sha256"] = sha256(canonical_bytes(row["event"]))
        lines[1] = canonical_bytes(row) + b"\n"
    paused["journal"].write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="Invalid source-only journal"):
        paused["execute"]()
    assert len(paused["client"].calls) == 3


def test_concurrent_execution_refused(run):
    with _locked(run["directory"]), pytest.raises(RuntimeError, match="execution lock"):
        run["execute"]()
    run["factory"].assert_not_called()


def test_cli_requires_separate_approval():
    with pytest.raises(SystemExit) as exc:
        run_source_only_pilot.main(["--execute"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        run_source_only_pilot.main(["--freeze"])
    assert exc.value.code == 2


def test_evaluation_alignment_resources_and_artifact_integrity(run):
    root = run["root"]
    for name in [*FROZEN_FILES, "manifest.json"]:
        relative = PARENT_DIR / name
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    script = root / "scripts/evaluate_source_only_pilot.py"
    script.parent.mkdir()
    script.write_text("# test provenance", encoding="utf-8")
    assert run["execute"]() == 30
    bundle, manifest = evaluation.evaluate_source_only(root, run["protocol"], run["tasks"], run["gold"])
    report = bundle["evaluation_report"]
    assert report["classification"]["planned"] == 30
    assert report["classification"]["valid_predictions"] == 27
    assert report["classification"]["unresolved_attempted"] == 3
    assert report["resources"]["attempt_level"]["total_tokens"]["missing_count"] == 30
    assert report["resources"]["attempt_level"]["retrieval_calls"]["recorded_total"] == 0
    assert report["retrieval"]["applicable"] is False
    assert bundle["provided_evidence_contract"]["structurally_valid_predictions"] == 27
    assert bundle["paired_correctness"]["all_planned"]["planned"] == 30
    assert bundle["paired_correctness"]["both_valid"]["planned"] == 27
    assert bundle["recorded_qwen_b2_classification"]["correct_predictions"] == 23
    evaluation.write_evaluation(run["directory"], bundle, manifest)
    assert sha256((run["directory"] / "report.json").read_bytes()) == manifest["report"]["sha256"]
    with pytest.raises(FileExistsError):
        evaluation.write_evaluation(run["directory"], bundle, manifest)
    with pytest.raises(ValueError, match="gold order"):
        evaluation.evaluate_source_only(root, run["protocol"], run["tasks"], run["gold"].iloc[::-1])
    path = root / PARENT_DIR / "reports/b2_qwen.json"
    path.write_bytes(b"x" + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        evaluation.evaluate_source_only(root, run["protocol"], run["tasks"], run["gold"])


IDENTITY_DEFECTS = [
    ("actual_model", "wrong-model"),
    ("actual_model", None),
    ("model_revision", "wrong-revision"),
    ("model_revision", None),
]


def identity_result(protocol, status):
    config = protocol["backbone"]
    raw = {
        "ok": '{"verdict":"NEI","explanation":"fake","evidence_ids":[]}',
        "invalid_output": "{",
        "empty_response": "",
        "incomplete": '{"verdict":',
        "error": None,
    }[status]
    parsed = VerificationResult.model_validate_json(raw) if status == "ok" else None
    result = InferenceResult("qwen", config["model"], status, actual_model=config["model"],
                             model_revision=config["revision"], raw_response=raw, parsed=parsed)
    return result


@pytest.mark.parametrize("status", ["ok", "invalid_output", "empty_response", "incomplete"])
@pytest.mark.parametrize(("field", "observed"), IDENTITY_DEFECTS)
def test_completed_generation_requires_pinned_identity(prepared, status, field, observed):
    protocol, _, _ = prepared
    result = identity_result(protocol, status)
    value = {
        **result.to_dict(), "predicted_verdict": "NEI" if status == "ok" else None,
        "pipeline_seconds": 0.1, "generation_calls": 1, "generation_successful_calls": 1,
        "retrieval_calls": 0, "retrieval_successful_calls": 0, "provided_evidence_ids": ["E1"],
    }
    runner._validate_result(value, protocol)
    with pytest.raises(ValueError, match=f"model identity mismatch: {field}"):
        runner._validate_result({**value, field: observed}, protocol)


@pytest.mark.parametrize(("field", "observed"), [
    ("actual_model", "wrong-model"), ("model_revision", "wrong-revision"),
])
def test_error_identity_allows_unknown_but_rejects_contradiction(prepared, field, observed):
    protocol, _, _ = prepared
    result = identity_result(protocol, "error")
    value = {
        **result.to_dict(), "predicted_verdict": None, "pipeline_seconds": 0.1,
        "generation_calls": 1, "generation_successful_calls": 0,
        "retrieval_calls": 0, "retrieval_successful_calls": 0, "provided_evidence_ids": ["E1"],
    }
    runner._validate_result(value, protocol)
    runner._validate_result({**value, "actual_model": None, "model_revision": None}, protocol)
    with pytest.raises(ValueError, match=f"model identity mismatch: {field}"):
        runner._validate_result({**value, field: observed}, protocol)


@pytest.mark.parametrize(("field", "observed"), IDENTITY_DEFECTS)
def test_runner_blocks_untrusted_success_without_terminal_or_retry(run, monkeypatch, field, observed):
    result = identity_result(run["protocol"], "ok")
    setattr(result, field, observed)
    generate = Mock(return_value=result)
    monkeypatch.setattr(run["client"], "generate_structured", generate)
    with pytest.raises(ValueError, match=f"model identity mismatch: {field}"):
        run["execute"]()
    events = [json.loads(line)["event"] for line in run["journal"].read_bytes().splitlines()]
    assert [event["kind"] for event in events] == ["session", "started"]
    with pytest.raises(RuntimeError, match="Ambiguous"):
        run["execute"]()
    generate.assert_called_once()


@pytest.mark.parametrize(("terminal_index", "field", "observed"), [
    *((0, field, observed) for field, observed in IDENTITY_DEFECTS),
    (2, "actual_model", "wrong-model"),
    (2, "model_revision", "wrong-revision"),
])
def test_recomputed_checksum_does_not_authorize_identity_drift(run, terminal_index, field, observed):
    assert run["execute"]() == 30
    lines = run["journal"].read_bytes().splitlines(keepends=True)
    index = [i for i, line in enumerate(lines) if json.loads(line)["event"]["kind"] == "terminal"][terminal_index]
    row = json.loads(lines[index])
    row["event"]["result"][field] = observed
    row["sha256"] = sha256(canonical_bytes(row["event"]))
    lines[index] = canonical_bytes(row) + b"\n"
    raw = b"".join(lines)
    run["journal"].write_bytes(raw)
    with pytest.raises(ValueError, match=f"model identity mismatch: {field}"):
        runner.read_journal(io.BytesIO(raw), run["protocol"], run["tasks"])
    with pytest.raises(ValueError, match=f"model identity mismatch: {field}"):
        evaluation.evaluate_source_only(run["root"], run["protocol"], run["tasks"], run["gold"])
    assert not (run["directory"] / "report.json").exists()
    assert not (run["directory"] / "manifest.json").exists()
    assert len(run["client"].calls) == 30


def test_completed_review_and_saved_artifact_integrity(run):
    from evaluation.source_only_review import completed_review

    root = run["root"]
    for name in [*FROZEN_FILES, "manifest.json"]:
        relative = PARENT_DIR / name
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    script = root / "scripts/evaluate_source_only_pilot.py"
    script.parent.mkdir()
    script.write_text("# test provenance", encoding="utf-8")
    assert run["execute"]() == 30
    bundle, manifest = evaluation.evaluate_source_only(root, run["protocol"], run["tasks"], run["gold"])
    evaluation.write_evaluation(run["directory"], bundle, manifest)
    reviewed, rows = completed_review(root, run["protocol"], run["tasks"], run["gold"])
    assert reviewed["paired_correctness"] == bundle["paired_correctness"]
    assert rows["record_id"].tolist() == run["protocol"]["pilot_record_ids"]
    assert rows["b2_correct"].sum() == 23
    assert rows["source_only_outcome"].eq("failure").sum() == 3
    assert rows.loc[rows["source_only_outcome"].eq("failure"), "source_only_verdict"].isna().all()
    assert rows["source_rank_in_b2"].isna().sum() == 1
    assert rows.loc[rows["source_rank_in_b2"].isna(), "record_id"].tolist() == ["dev:1872"]
    path = run["directory"] / "report.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="stored report fingerprint"):
        completed_review(root, run["protocol"], run["tasks"], run["gold"])
