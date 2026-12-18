# Independent ChatGPT audit — Phase 1.6.7 source-only diagnostic
Date: 2026-12-19 (Asia/Saigon). Local workspace HEAD at review: f5b52d1.
Decision: **CONDITIONAL PASS for offline implementation; HOLD official freeze and real diagnostic execution until the blocking provenance issue is fixed, independently retested, and the researcher approves.** Phase 1.6.7 remains open.

## Independent checks executed
Read the handoff, checkpoint, Codex self-audit, source-only protocol/runner/evaluator/CLIs/tests, shared Qwen client and provenance helpers, and refactored notebook. Created review-only .ai-bridge/test_source_only_independent_audit.py; no edits to production source. Test activates the pinned cached dataset before datasets imports and guards network sockets, real Qwen load/generation, Gemini generation and BM25 retrieval during notebook replay.

Command: `pytest -q -rx -p no:cacheprovider .ai-bridge/test_source_only_independent_audit.py tests`
Exit 0; 337 passed, 2 xfailed, 8 warnings in 72.22s. No skipped tests. All original 335 tests (including 19 focused source-only cases) passed; two additional independent checks passed. The two XFAIL probes are reproduced deficiencies, deliberately marked strict xfail, NOT successful rejection tests. Eight warning occurrences are all the existing Pandas4Warning in the shared parent matched_protocol.py:92 triggered during multiple replays.

Independent checks:
- Candidate reconstructed using pinned dataset; canonical candidate bytes match disk; 2,751 bytes.
- Source mapping SHA-256: 416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1
- Task payload SHA-256: c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3
- Candidate SHA-256: 2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a
- E8: 30/30 sources available; 22 rank 1, 7 rank 2–5, 1 miss; recorded B2 valid 30, correct 23.
- Guarded local notebook 07 E1–E9 replay passes, returned E9 task and protocol bytes match independently prepared candidate. Exact E1–E7 prefix matches saved pre-task local notebook (SHA 0bef4f1f7a7d42ef34e7cca0621ebd217be2eadc25772fc6215cd32aa5b2f41b); 9 cells preserved.
- Guarded notebook 06 replay passes all seven historical/matched integrity/equivalence flags.
- Source-only actual artifact directory contains only protocol_candidate.json. No official freeze or real journal/results.
- Strict Marimo CLI and Ruff were attempted but denied by connector's safe-command allowlist; those command-specific results and standalone CLI --check remain Codex-reported (not claimed as independently rerun). The guarded replay and test checks independently establish the core behavior.

## Blocking finding — terminal result provenance is not fail-closed
Location: src/verification/source_only_runner.py:38–56 (_validate_result).
It checks requested_model against the frozen config, permits model_revision in (None, pinned_revision), and does not check actual_model at all. Thus an otherwise valid success with actual_model="wrong-model" and pinned revision, or actual_model="Qwen/Qwen3-8B" and revision=None, passes validation. These are observed XFAILs with synthetic terminal values, not hypothetical source-only scientific results. Normal pinned QwenClient generates identity metadata; this is a validation defect in the journal trust boundary, not evidence that a real inference has used a wrong model. A checksum protects stored bytes, not whether identity fields are scientifically valid. The journal will accept such correctly encoded contradictory or incomplete success metadata and a valid prediction can reach evaluation.

Required correction:
1. For status ok, require exact actual_model and model_revision equal to frozen model/revision. For any non-null observed actual_model/revision on other statuses, reject contradiction; require identity for statuses known to originate from completed generation when QwenClient semantics guarantee those fields. Error before successful model observation may have null identity. Document the semantics; do not invent metadata on observed failures.
2. Update fake client fixtures to accurately represent pinned successful generation, without adding fabricated observations to real failures. Regression tests for accepted correct identity, wrong/missing actual_model, wrong/missing revision, legitimate failure with unknown identity, and contradictory failure identity. Exercise live runner validation and replay of a malformed terminal with recomputed checksum; ensure rejection before report and without GPU.
3. Remove strict xfail markers from the two review probes once fixed (or replace with equivalent ordinary regression tests and retain historical review result). Rerun full suite and guarded replay against the same pinned cache. Preserve exact candidate and parent artifacts and original notebook E1–E7.

## Nonblocking / procedural gates
- On resume, prepare_session loads Qwen before comparing session provenance; mismatches stop prior to generation but can waste GPU loading. Consider early source/runtime identity checks; not required to change the protocol.
- Evaluator's lower-level API relies on caller passing verified gold. CLI uses prepare_candidate and verified frozen dataset; document that precondition rather than suggesting the evaluator alone authenticates arbitrary supplied gold.
- Real run requires verified archive/manifest and clean approved source snapshot, locked runtime/GPU verification and cached pinned model; exact Molab notebook export remains unverified against local notebook. Do not infer exact Molab/local byte equality from local replay.
- Human understanding gate remains pending. Source-only is an oracle-context diagnostic, not end-to-end, not a gold-label correction, not an upper bound, and its paired difference against recorded B2 is descriptive rather than a pure causal estimate. Keep official gold, matched journal/reports and pilot unchanged.
- Evaluation is verified with fake-client artifacts only; real source-only results remain absent.

No model loading, GPU inference, API calls, official freeze, actual result writes, stage, commit, or phase closure were performed by this audit. Only independent audit test and bridge review/handoff files were written. Researcher authorization remains mandatory, separately, for freeze and actual execution.
