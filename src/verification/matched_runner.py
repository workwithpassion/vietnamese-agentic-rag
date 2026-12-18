"""Durable, single-attempt dispatch of the frozen B1/B2 schedule."""

import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from llm import InferenceResult, LLMClient
from verification.direct_llm import predict_direct
from verification.matched_protocol import (
    PROTOCOL_SHA256,
    canonical_bytes,
    execution_schedule,
    sha256,
    validate_protocol,
    verify_pilot,
)
from verification.naive_rag import predict_naive_rag

STATUSES = {"ok", "error", "invalid_output", "empty_response", "incomplete"}
RESULT_FIELDS = set(InferenceResult("", "", "error").to_dict()) | {
    "predicted_verdict", "pipeline_seconds", "retrieval_calls",
    "retrieval_successful_calls", "generation_calls", "generation_successful_calls",
    "transport_activity", "retrieved_ids", "retrieved_documents",
}


@contextmanager
def _locked(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    # Keep the lock file in place so every process locks the same file.
    with (directory / "execution.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Cannot acquire the matched execution lock") from exc
        yield


def _session_provenance(metadata: dict) -> dict:
    file_hashes = metadata["source"]["file_sha256"]
    environment = metadata["environment"]
    if not (
        isinstance(file_hashes, dict) and file_hashes
        and isinstance(environment, dict)
        and environment.keys() >= {"python", "platform", "packages", "gpu"}
        and isinstance(environment["packages"], dict) and environment["packages"]
    ):
        raise ValueError("Incomplete matched session provenance")
    return {"source file hashes": file_hashes, "runtime environment": environment}


def _read_journal(journal, schedule: list[dict], backbones: dict) -> tuple[int, dict]:
    completed = 0
    pending = False
    session = None
    sessions = set()
    provenance_by_provider = {}
    for number, line in enumerate(journal, start=1):
        try:
            row = json.loads(line)
            event = row["event"]
            if line != canonical_bytes(row) + b"\n" or sha256(canonical_bytes(event)) != row["sha256"]:
                raise ValueError("Invalid journal encoding or checksum")
            if event["protocol_sha256"] != PROTOCOL_SHA256:
                raise ValueError("Protocol fingerprint mismatch")
            if completed == len(schedule):
                raise ValueError("Unexpected event after the final task")
            task = schedule[completed]
            session_id = event["session_id"]
            if event["kind"] == "session":
                provider = event["provider"]
                if pending or session_id in sessions or provider != task["provider"]:
                    raise ValueError("Unexpected session")
                if event["configuration"] != backbones[provider]:
                    raise ValueError(f"{provider} session configuration differs from the frozen protocol")
                provenance = _session_provenance(event["metadata"])
                if provenance_by_provider.setdefault(provider, provenance) != provenance:
                    raise ValueError(f"{provider} session provenance differs from its first session")
                session = (session_id, provider)
                sessions.add(session_id)
                continue
            if (
                session != (session_id, task["provider"])
                or any(event[key] != value for key, value in task.items())
            ):
                raise ValueError("Unknown, duplicate or out-of-order task")
            if event["kind"] == "started" and not pending:
                pending = True
            elif event["kind"] == "terminal" and pending:
                result = event["result"]
                if (
                    set(result) != RESULT_FIELDS
                    or result["provider"] != task["provider"].lower()
                    or result["status"] not in STATUSES
                ):
                    raise ValueError("Invalid terminal result")
                pending = False
                completed += 1
            else:
                raise ValueError("Unexpected or duplicate task event")
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid matched journal entry {number}: {exc}") from None
    if pending:
        raise RuntimeError(f"Ambiguous started task without terminal result: {schedule[completed]}")
    return completed, provenance_by_provider


def _append(journal, event: dict) -> None:
    row = {"event": event, "sha256": sha256(canonical_bytes(event))}
    journal.write(canonical_bytes(row) + b"\n")
    journal.flush()
    os.fsync(journal.fileno())


def _attempt(task, claim, client, retriever, top_k, requested_model):
    generation_calls = 0
    retrieval_calls = 0
    retrieved = None
    inferred = None

    def generate_structured(**kwargs):
        nonlocal generation_calls, inferred
        if generation_calls:
            raise RuntimeError("Only one generation attempt is allowed per task")
        generation_calls += 1
        inferred = client.generate_structured(**kwargs)
        return inferred

    def retrieve(**kwargs):
        nonlocal retrieval_calls, retrieved
        if retrieval_calls:
            raise RuntimeError("Only one retrieval attempt is allowed per B2 task")
        retrieval_calls += 1
        retrieved = retriever.retrieve(**kwargs)
        return retrieved

    started = perf_counter()
    observed_client = SimpleNamespace(generate_structured=generate_structured)
    try:
        if task["method"] == "B1":
            result = predict_direct(observed_client, claim)
        else:
            observed_retriever = SimpleNamespace(retrieve=retrieve)
            _, result = predict_naive_rag(observed_client, observed_retriever, claim, top_k=top_k)
    except Exception as exc:  # noqa: BLE001 -- persist a sanitized terminal result
        result = InferenceResult(
            provider=client.provider, requested_model=requested_model,
            status="error", error_type=type(exc).__name__,
        )
    pipeline_seconds = perf_counter() - started
    fields = result.to_dict()
    generation_succeeded = inferred is not None and inferred.status != "error"
    if not generation_calls or result.error_type == "MissingAPIKey":
        transport = "not_called"
    elif task["provider"] == "Qwen":
        transport = "local_only"
    elif generation_succeeded:
        transport = "response_observed"
    else:
        transport = "unknown"
    return {
        **fields,
        "predicted_verdict": fields["parsed"]["verdict"] if result.status == "ok" else None,
        "pipeline_seconds": pipeline_seconds,
        "retrieval_calls": retrieval_calls,
        "retrieval_successful_calls": int(retrieved is not None),
        "generation_calls": generation_calls,
        "generation_successful_calls": int(generation_succeeded),
        "transport_activity": transport,
        "retrieved_ids": None if retrieved is None else [doc["document_id"] for doc in retrieved],
        "retrieved_documents": retrieved,
    }


def run_matched(
    protocol: dict,
    pilot_inputs,
    verified_retriever,
    client: LLMClient,
    provider: str,
    output_dir: Path,
    *,
    authorized: bool,
    prepare_session,
) -> int:
    """Execute never-started tasks and return the number newly made terminal."""
    if authorized is not True:
        raise ValueError("Explicit matched pilot authorization is required")
    validate_protocol(protocol)
    verify_pilot(pilot_inputs, protocol)
    if provider not in protocol["backbones"]:
        raise ValueError("Select Qwen or Gemini")
    config = protocol["backbones"][provider]
    if client.provider != config["provider"] or client.configuration() != config:
        raise ValueError("Client configuration differs from the frozen protocol")
    schedule = execution_schedule(protocol)
    tasks = [task for task in schedule if task["provider"] == provider]
    if len(tasks) != 60:
        raise ValueError("Expected exactly 60 tasks for the selected provider")
    claims = dict(pilot_inputs.itertuples(index=False, name=None))

    with _locked(output_dir), (output_dir / "execution.jsonl").open("a+b") as journal:
        journal.seek(0)
        completed, provenance_by_provider = _read_journal(journal, schedule, protocol["backbones"])
        remaining = [task for task in tasks if task["execution_index"] > completed]
        if not remaining:
            return 0
        if remaining[0]["execution_index"] != completed + 1:
            raise RuntimeError("Complete the Qwen pilot in this directory before starting Gemini")
        metadata = prepare_session()
        provenance = _session_provenance(metadata)
        if provider in provenance_by_provider:
            changed = [
                key for key, value in provenance.items()
                if value != provenance_by_provider[provider][key]
            ]
            if changed:
                raise ValueError(f"Cannot resume {provider}: changed {', '.join(changed)}")
        # Persist directory entries as well as journal contents on Molab/Linux.
        if os.name != "nt":
            for path in (output_dir, output_dir.parent):
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        identity = {"protocol_sha256": PROTOCOL_SHA256, "session_id": uuid4().hex}
        _append(journal, {
            **identity, "kind": "session", "provider": provider,
            "started_at_utc": datetime.now(UTC).isoformat(),
            "configuration": config, "metadata": metadata,
        })
        for task in remaining:
            event = {**identity, **task}
            _append(journal, {**event, "kind": "started"})
            result = _attempt(
                task, claims[task["record_id"]], client, verified_retriever,
                protocol["methods"]["B2"]["retrieval_top_k"], config["model"],
            )
            _append(journal, {**event, "kind": "terminal", "result": result})
        return len(remaining)
