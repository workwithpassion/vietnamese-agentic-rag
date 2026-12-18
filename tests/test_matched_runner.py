import json
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from evaluation.resource_metrics import evaluate_resources
from llm import DirectVerificationResult, InferenceResult, VerificationResult
from scripts import run_matched_pilot
from verification import matched_protocol as frozen
from verification import matched_runner as runner
from verification.naive_rag import B2_TOP_K


@pytest.fixture
def protocol():
    return frozen.load_protocol(run_matched_pilot.ROOT / frozen.PROTOCOL_PATH)


@pytest.fixture
def inputs(protocol, monkeypatch):
    # The replay verifies the actual data; the journal tests use isolated claims.
    frame = pd.DataFrame({
        "record_id": protocol["pilot_record_ids"],
        "claim": [f"claim {i}" for i in range(30)],
    })
    monkeypatch.setattr(frozen, "fingerprint", lambda data, columns: protocol["pilot_fingerprint"])
    return frame


def events(path):
    return [json.loads(line)["event"] for line in path.read_bytes().splitlines()]


def test_frozen_protocol_and_schedule(protocol, workspace_tmp_path):
    path = run_matched_pilot.ROOT / frozen.PROTOCOL_PATH
    assert frozen.canonical_bytes(protocol) == path.read_bytes()
    assert len(path.read_bytes()) == 2587
    assert frozen.sha256(path.read_bytes()) == frozen.PROTOCOL_SHA256
    with pytest.raises(ValueError, match="SHA-256"):
        frozen.load_protocol(path, "0" * 64)
    invalid = workspace_tmp_path / "protocol.json"
    invalid.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        frozen.load_protocol(invalid)
    with pytest.raises(ValueError, match="frozen"):
        frozen.validate_protocol(dict(protocol, planned_samples=29))
    schedule = frozen.execution_schedule(protocol)
    assert len({(row["provider"], row["method"], row["record_id"]) for row in schedule}) == 120
    assert [row["execution_index"] for row in schedule] == list(range(1, 121))
    assert [row["provider"] for row in schedule] == ["Qwen"] * 60 + ["Gemini"] * 60
    for start in (0, 60):
        assert [row["record_id"] for row in schedule[start:start + 60]] == [
            record_id for record_id in protocol["pilot_record_ids"] for _ in range(2)
        ]
        assert [row["method"] for row in schedule[start:start + 60]] == ["B1", "B2", "B2", "B1"] * 15


def test_actual_bm25_configuration(protocol, monkeypatch):
    docs = pd.DataFrame([
        {"document_id": "S2", "text": "claim 2"},
        {"document_id": "S1", "text": "claim 1"},
        {"document_id": "S3", "text": "different words"},
        {"document_id": "S4", "text": "extra words"},
        {"document_id": "S5", "text": "more words"},
    ])
    with pytest.raises(ValueError, match="corpus"):
        frozen.build_verified_retriever(docs, protocol)
    monkeypatch.setattr(frozen, "fingerprint", lambda *args: protocol["dataset_fingerprints"]["retrieval_documents"])
    retriever = frozen.build_verified_retriever(docs, protocol)
    assert {"corpus": "train_only", **retriever.configuration(B2_TOP_K)} == protocol["retrieval_configuration"]
    assert [row["document_id"] for row in retriever.retrieve("claim", 5)] == ["S1", "S2"]
    assert retriever.retrieve("alien", 5) == []
    monkeypatch.setattr("retrieval.bm25.K1", 2.0)
    with pytest.raises(ValueError, match="configuration"):
        frozen.build_verified_retriever(docs, protocol)


@pytest.fixture
def pilot_run(protocol, inputs, workspace_tmp_path):
    journal = workspace_tmp_path / "execution.jsonl"
    docs = [
        {"document_id": "S2", "text": "evidence two", "rank": 1, "score": 2.0},
        {"document_id": "S1", "text": "evidence one", "rank": 2, "score": 1.0},
    ]
    retriever = SimpleNamespace(retrieve=Mock(return_value=docs))
    clients = {}
    for provider in protocol["backbones"]:
        config = protocol["backbones"][provider]
        client = SimpleNamespace(
            provider=config["provider"],
            configuration=Mock(return_value=config),
            generate_structured=Mock(),
        )

        def generate(*, _client=client, _model=config["model"], **kwargs):
            # Read from a separate handle while the call is in flight.
            started = events(journal)[-1]
            assert started["kind"] == "started"
            cid = protocol["pilot_record_ids"].index(started["record_id"])
            if kwargs["schema"] is DirectVerificationResult:
                assert set(kwargs) == {"user_prompt", "system_prompt", "schema"}
                assert kwargs["user_prompt"].endswith(f'"claim {cid}"')
                parsed = DirectVerificationResult(verdict="SUPPORTED", explanation="ok")
            else:
                assert kwargs["schema"] is VerificationResult
                assert kwargs["allowed_evidence_ids"] == {"S1", "S2"}
                assert json.loads(kwargs["user_prompt"]) == {
                    "claim": f"claim {cid}",
                    "evidence": [{"document_id": d["document_id"], "text": d["text"]} for d in docs],
                }
                parsed = VerificationResult(verdict="SUPPORTED", explanation="ok", evidence_ids=["S2"])
            if started["execution_index"] in (2, 62):
                raise TimeoutError("private failure")
            return InferenceResult(_client.provider, _model, "ok", parsed=parsed, raw_response="raw")

        client.generate_structured.side_effect = generate
        clients[provider] = client

    metadata = {
        provider: {
            "source": {"file_sha256": {"src/run.py": "a" * 64}, "dirty": False},
            "environment": {
                "python": "3.13.11",
                "platform": "linux" if provider == "Qwen" else "windows",
                "packages": {"torch": "2.11.0" if provider == "Qwen" else None},
                "gpu": {"default_device": "BF16 GPU"} if provider == "Qwen" else None,
            },
            "model_loading_seconds": None,
        }
        for provider in clients
    }
    prepare = Mock(side_effect=metadata.__getitem__)

    def execute(provider="Qwen", authorized=True, frame=inputs):
        return runner.run_matched(
            protocol, frame, retriever, clients[provider], provider, journal.parent,
            authorized=authorized, prepare_session=lambda: prepare(provider),
        )

    return SimpleNamespace(
        execute=execute, journal=journal, retriever=retriever, clients=clients,
        prepare=prepare, metadata=metadata,
    )


def test_complete_pilot_and_skip_all_terminal_results(pilot_run):
    run = pilot_run
    with pytest.raises(ValueError, match="authorization"):
        run.execute(authorized=False)
    with pytest.raises(RuntimeError, match="Qwen"):
        run.execute("Gemini")
    run.prepare.assert_not_called()
    assert run.execute() == 60
    assert run.execute() == 0
    assert run.execute("Gemini") == 60
    assert run.execute("Gemini") == 0
    assert run.execute() == 0
    assert run.prepare.call_count == 2
    records = events(run.journal)
    terminal = [row for row in records if row["kind"] == "terminal"]
    assert len(records) == 242 and len(terminal) == 120
    assert all(row["protocol_sha256"] == frozen.PROTOCOL_SHA256 for row in records)
    for client in run.clients.values():
        assert client.generate_structured.call_count == 60
        assert {call.kwargs["schema"] for call in client.generate_structured.call_args_list} == {
            DirectVerificationResult, VerificationResult,
        }
    assert run.retriever.retrieve.call_count == 60
    direct, rag = (row["result"] for row in terminal[:2])
    assert direct["retrieval_calls"] == direct["retrieval_successful_calls"] == 0
    assert direct["retrieved_ids"] is direct["retrieved_documents"] is None
    assert direct["input_tokens"] is None and direct["raw_response"] == "raw"
    assert direct["predicted_verdict"] == "SUPPORTED"
    assert rag["retrieval_calls"] == rag["retrieval_successful_calls"] == 1
    assert rag["retrieved_ids"] == ["S2", "S1"]
    assert rag["status"] == "error" and rag["predicted_verdict"] is None
    assert rag["generation_calls"] == 1 and rag["generation_successful_calls"] == 0
    assert terminal[61]["result"]["transport_activity"] == "unknown"
    assert b"private failure" not in run.journal.read_bytes()
    b1_qwen = pd.DataFrame([
        {**row["result"], "record_id": row["record_id"], "attempt_index": row["execution_index"]}
        for row in terminal if row["provider"] == "Qwen" and row["method"] == "B1"
    ])
    _, summaries = evaluate_resources(b1_qwen)
    assert summaries["retrieval_calls"]["recorded_total"] == 0
    assert summaries["retrieval_calls"]["observed_count"] == 30
    assert summaries["retrieval_calls"]["missing_count"] == 0


@pytest.fixture
def paused_pilot_run(pilot_run, monkeypatch):
    # Simulate a clean stop before task 3 is durably started.
    append = runner._append

    def stop_before_third(journal, event):
        if event["kind"] == "started" and event["execution_index"] == 3:
            raise KeyboardInterrupt
        append(journal, event)

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_append", stop_before_third)
        with pytest.raises(KeyboardInterrupt):
            pilot_run.execute()
    return pilot_run


def test_resume_only_never_started_tasks(paused_pilot_run):
    run = paused_pilot_run
    # These session observations do not establish source or runtime identity.
    run.metadata["Qwen"]["model_loading_seconds"] = 23.5
    run.metadata["Qwen"]["source"]["dirty"] = True
    assert run.execute() == 58
    assert run.clients["Qwen"].generate_structured.call_count == 60


@pytest.mark.parametrize(
    ("change", "message"), [("source", "source file hashes"), ("runtime", "runtime environment")],
)
def test_resume_rejects_changed_provenance(paused_pilot_run, change, message):
    run = paused_pilot_run
    before = run.journal.read_bytes()
    if change == "source":
        run.metadata["Qwen"]["source"]["file_sha256"]["src/run.py"] = "b" * 64
    else:
        run.metadata["Qwen"]["environment"]["packages"]["torch"] = "different"
    with pytest.raises(ValueError, match=f"Cannot resume Qwen: changed {message}"):
        run.execute()
    assert run.journal.read_bytes() == before
    assert run.clients["Qwen"].generate_structured.call_count == 2


@pytest.mark.parametrize("change", ["configuration", "provenance"])
def test_resume_rejects_inconsistent_recorded_session(paused_pilot_run, change):
    run = paused_pilot_run
    session = events(run.journal)[0]
    session["session_id"] = "second-session"
    if change == "configuration":
        session["configuration"]["temperature"] = 0.1
    else:
        session["metadata"]["environment"]["gpu"]["default_device"] = "different"
    with run.journal.open("ab") as journal:
        runner._append(journal, session)
    with pytest.raises(ValueError, match=f"Qwen session {change} differs"):
        run.execute()
    assert run.clients["Qwen"].generate_structured.call_count == 2


def test_ambiguous_started_task_stops_resume(pilot_run):
    run = pilot_run
    client = run.clients["Qwen"]
    client.generate_structured.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run.execute()
    with pytest.raises(RuntimeError, match="Ambiguous"):
        run.execute()
    client.generate_structured.assert_called_once()


@pytest.mark.parametrize("defect", ["truncated", "corrupt", "duplicate", "unknown", "protocol"])
def test_invalid_journal_stops_resume(pilot_run, defect):
    run = pilot_run
    assert run.execute() == 60
    rows = run.journal.read_bytes().splitlines(keepends=True)
    first_terminal = json.loads(rows[2])["event"]
    next_started = json.loads(rows[3])["event"]
    # Keep a valid prefix so corruption is tested before the schedule ends.
    run.journal.write_bytes(b"".join(rows[:3]))
    with run.journal.open("ab") as journal:
        if defect == "truncated":
            journal.write(b'{"event":')
        elif defect == "corrupt":
            journal.write(b'{"event":{},"sha256":"invalid"}\n')
        elif defect == "duplicate":
            runner._append(journal, first_terminal)
        elif defect == "unknown":
            runner._append(journal, dict(next_started, record_id="dev:unknown"))
        else:
            runner._append(journal, dict(next_started, protocol_sha256="0" * 64))
    with pytest.raises(ValueError, match="Invalid matched journal"):
        run.execute()
    assert run.clients["Qwen"].generate_structured.call_count == 60


def test_concurrent_execution_is_rejected(pilot_run):
    run = pilot_run
    with runner._locked(run.journal.parent), pytest.raises(RuntimeError, match="execution lock"):
        run.execute()
    run.prepare.assert_not_called()


def test_gold_columns_rejected(pilot_run, inputs):
    with pytest.raises(ValueError, match="Pilot inputs"):
        pilot_run.execute(frame=inputs.assign(verdict="NEI", source_document_id="secret"))
    pilot_run.prepare.assert_not_called()


def test_entrypoint_requires_authorization(monkeypatch):
    load = Mock(side_effect=AssertionError("Preflight ran without authorization"))
    monkeypatch.setattr(run_matched_pilot, "load_viwikifc", load)
    runpy.run_path(str(run_matched_pilot.__file__))
    with pytest.raises(SystemExit) as exc:
        run_matched_pilot.main(["--provider", "Qwen", "--protocol-sha256", frozen.PROTOCOL_SHA256])
    assert exc.value.code == 2
    load.assert_not_called()
