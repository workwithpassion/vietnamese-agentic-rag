"""Durable, isolated Qwen source-only diagnostic journal and dispatch."""

import json
import os
import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pydantic import ValidationError

from llm import InferenceResult, VerificationResult
from llm.schemas import EvidenceValidationError, validate_structured_output
from verification.matched_protocol import canonical_bytes, sha256
from verification.matched_runner import STATUSES, _append, _locked, _session_provenance
from verification.naive_rag import B2_SYSTEM_PROMPT
from verification.source_only_protocol import (
    CANDIDATE_SHA256,
    require_frozen,
    validate_tasks,
)

RESULT_FIELDS = set(InferenceResult("", "", "error").to_dict()) | {
    "predicted_verdict", "pipeline_seconds", "generation_calls", "generation_successful_calls",
    "retrieval_calls", "retrieval_successful_calls", "provided_evidence_ids",
}


def task_identity(task: dict) -> dict:
    return {
        "execution_index": task["execution_index"], "attempt_index": task["attempt_index"],
        "record_id": task["record_id"], "task_sha256": sha256(canonical_bytes(task)),
    }


def _validate_result(result: dict, protocol: dict) -> None:
    config = protocol["backbone"]
    if (
        set(result) != RESULT_FIELDS or result["provider"] != "qwen"
        or result["requested_model"] != config["model"] or result["status"] not in STATUSES
        or any(type(result[key]) is not int for key in ("generation_calls", "generation_successful_calls", "retrieval_calls", "retrieval_successful_calls"))
        or result["generation_calls"] != 1 or result["generation_successful_calls"] not in (0, 1)
        or result["generation_successful_calls"] != int(result["status"] != "error")
        or result["retrieval_calls"] != 0 or result["retrieval_successful_calls"] != 0
        or result["provided_evidence_ids"] != ["E1"]
    ):
        raise ValueError("Invalid source-only terminal result")
    # The loaded Qwen client records both identities before generation. All
    # non-error statuses therefore require both, including empty, incomplete
    # and invalid output. Exceptions before identity is known may leave nulls.
    for field, expected in (("actual_model", config["model"]), ("model_revision", config["revision"])):
        observed = result[field]
        if observed != expected and (result["status"] != "error" or observed is not None):
            raise ValueError(f"Source-only model identity mismatch: {field}")
    if result["status"] == "ok":
        parsed = validate_structured_output(result["raw_response"], VerificationResult, {"E1"})
        if parsed.model_dump(mode="json") != result["parsed"] or parsed.verdict != result["predicted_verdict"]:
            raise ValueError("Source-only parsed prediction mismatch")
    elif result["parsed"] is not None or result["predicted_verdict"] is not None:
        raise ValueError("Source-only failure must not contain a prediction")


def _provenance(metadata: dict) -> dict:
    identity = _session_provenance(metadata)
    hashes = identity["source file hashes"]
    if not all(isinstance(name, str) and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
               for name, digest in hashes.items()):
        raise ValueError("Invalid session source file hashes")
    # Dirty state may change when the journal is written, but source identity
    # and any recorded snapshot hashes must stay consistent across sessions.
    source = metadata["source"]
    identity["source identity"] = {
        key: source.get(key) for key in ("origin", "sha", "manifest_sha256", "archive_sha256")
    }
    return identity


def read_journal(journal, protocol: dict, tasks: list[dict]) -> tuple[list[dict], list[dict]]:
    """Read a validated prefix. Ambiguous starts are errors, including during resume."""
    validate_tasks(protocol, tasks)
    sessions, terminals = [], []
    session_ids = set()
    active_session = None
    pending = False
    first_provenance = None
    common_fields = {"kind", "protocol_sha256", "experiment_id", "session_id"}
    for number, line in enumerate(journal, 1):
        try:
            row = json.loads(line)
            event = row["event"]
            if line != canonical_bytes(row) + b"\n" or row["sha256"] != sha256(canonical_bytes(event)):
                raise ValueError("Invalid encoding or checksum")
            if event["protocol_sha256"] != CANDIDATE_SHA256 or event["experiment_id"] != protocol["experiment_id"]:
                raise ValueError("Source-only protocol identity mismatch")
            if len(terminals) == len(tasks):
                raise ValueError("Event after completed workload")
            session_id = event["session_id"]
            if event["kind"] == "session":
                if (
                    set(event) != common_fields | {"configuration", "started_at_utc", "metadata"}
                    or pending or not isinstance(session_id, str) or not session_id or session_id in session_ids
                ):
                    raise ValueError("Unexpected or duplicate session")
                if event["configuration"] != protocol["backbone"]:
                    raise ValueError("Session configuration differs")
                provenance = _provenance(event["metadata"])
                if first_provenance is not None and provenance != first_provenance:
                    raise ValueError("Session provenance differs")
                first_provenance = provenance
                sessions.append(event)
                session_ids.add(session_id)
                active_session = session_id
                continue
            identity = task_identity(tasks[len(terminals)])
            fields = common_fields | identity.keys()
            if event["kind"] == "terminal":
                fields = fields | {"result"}
            if (set(event) != fields or active_session is None or session_id != active_session
                    or any(event[key] != value for key, value in identity.items())):
                raise ValueError("Unknown, duplicate, or out-of-order task")
            if event["kind"] == "started" and not pending:
                pending = True
            elif event["kind"] == "terminal" and pending:
                _validate_result(event["result"], protocol)
                terminals.append(event)
                pending = False
            else:
                raise ValueError("Unexpected task event")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid source-only journal entry {number}: {exc}") from None
    if pending:
        raise RuntimeError("Ambiguous started source-only task without terminal result")
    return sessions, terminals


def _attempt(client, task: dict, protocol: dict) -> dict:
    started = perf_counter()
    try:
        result = client.generate_structured(
            user_prompt=task["user_prompt"],
            schema=VerificationResult,
            system_prompt=B2_SYSTEM_PROMPT,
            allowed_evidence_ids={"E1"},
        )
    except Exception as exc:  # noqa: BLE001 -- redact exception text and retain failure
        result = InferenceResult("qwen", protocol["backbone"]["model"], "error", error_type=type(exc).__name__)
    if result.status == "ok":
        # Defensive check for injected clients; production LLMClient already validates.
        try:
            parsed = validate_structured_output(result.raw_response, VerificationResult, {"E1"})
            if result.parsed is None or result.parsed.model_dump(mode="json") != parsed.model_dump(mode="json"):
                raise ValueError("Parsed result mismatch")
        except (ValidationError, EvidenceValidationError, ValueError, TypeError) as exc:
            result = replace(result, status="invalid_output", parsed=None,
                             error_type=type(exc).__name__, error_code="source_only_validation")
    elif result.parsed is not None:
        result = replace(result, parsed=None)
    fields = result.to_dict()
    value = {
        **fields, "predicted_verdict": fields["parsed"]["verdict"] if result.status == "ok" else None,
        "pipeline_seconds": perf_counter() - started, "generation_calls": 1,
        "generation_successful_calls": int(result.status != "error"),
        "retrieval_calls": 0, "retrieval_successful_calls": 0, "provided_evidence_ids": ["E1"],
    }
    _validate_result(value, protocol)
    return value


def run_source_only(protocol: dict, tasks: list[dict], directory: Path, *, expected_sha256: str,
                    authorized: bool, client_factory, prepare_session) -> int:
    """Only never-started tasks run; completed workloads do not construct a client."""
    if authorized is not True:
        raise ValueError("Explicit source-only inference authorization required")
    validate_tasks(protocol, tasks)
    require_frozen(directory, protocol, expected_sha256)
    with _locked(directory), (directory / "execution.jsonl").open("a+b") as journal:
        journal.seek(0)
        sessions, terminals = read_journal(journal, protocol, tasks)
        remaining = tasks[len(terminals):]
        if not remaining:
            return 0
        client = client_factory()
        if client.provider != "qwen" or client.configuration() != protocol["backbone"]:
            raise ValueError("Source-only Qwen configuration differs")
        metadata = prepare_session(client)
        provenance = _provenance(metadata)
        if sessions and provenance != _provenance(sessions[0]["metadata"]):
            raise ValueError("Cannot resume: source or runtime provenance differs")
        if os.name != "nt":
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        identity = {"protocol_sha256": CANDIDATE_SHA256, "experiment_id": protocol["experiment_id"],
                    "session_id": uuid4().hex}
        _append(journal, {**identity, "kind": "session", "configuration": protocol["backbone"],
                          "started_at_utc": datetime.now(UTC).isoformat(), "metadata": metadata})
        for task in remaining:
            event = {**identity, **task_identity(task)}
            _append(journal, {**event, "kind": "started"})
            result = _attempt(client, task, protocol)
            _append(journal, {**event, "kind": "terminal", "result": result})
        return len(remaining)
