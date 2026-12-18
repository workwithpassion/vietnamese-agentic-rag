# Codex self-audit — Phase 1.6.7 source-only diagnostic infrastructure

**PASS for offline infrastructure only. Phase 1.6.7 remains open.** HEAD f5b52d1. Started with dirty README/notebook, untracked checkpoint/context/bridge files, candidate, E7 and annotation evidence, ZIP. Preserved unrelated work. No stage, commit, official freeze, real diagnostic journal/report, inference, model load, API call, network request or download. Fake-client freeze and execution only in temporary directories.

## Fingerprints and protocol equivalence

Independent original E1–E9 replay and refactored notebook replay both read the pinned cached High-Will/ViWikiFC revision 0089cbaac1a58458893b11c5cc067c4a37843f8c, checked all parent dataset fingerprints, and recomputed mapping, payload and candidate using dataset claim/source texts and B2 prompt constructor. CLI --check independently repeated reconstruction. The exact candidate raw bytes are 2751 bytes, compact sorted UTF-8 JSON without newline, preserving min_p=0.0.

| Fingerprint | SHA-256 |
|---|---|
| Source mapping | 416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1 |
| Task payload | c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3 |
| Candidate protocol | 2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a |

E8 30 planned/30 available/0 unavailable, rank1 22, rank2–5 7, miss 1, recorded Qwen B2 valid 30/correct 23. E1–E7 local bytes and 9-cell count checked against pre-task file. E8 explicit index uniqueness checks replace deprecated set_index(verify_integrity=True); E9 calls shared protocol helper and preserves outputs. Exact Molab export not supplied, functional equivalence only.

## Implementation

- src/verification/source_only_protocol.py validates frozen parent references and manifest, full dataset verification, pilot structure/order, corpus fingerprint, neutral E1 prompt, source mapping and task digests; candidate read-only verification, exclusive separate approved freeze, exact frozen-file requirement.
- src/verification/source_only_runner.py: source-only journal checksummed canonical UTF-8 session/started/terminal events, per-task digest and exclusive lock using existing generic helpers. Flush/fsync before call and after terminal; ambiguous/corrupt/duplicate/out-of-order or drift stops; skip all terminal outcomes, fully complete returns zero without client construction or model load. Same source file hashes, Git/snapshot identity and runtime profile, dirty state may vary. One existing Qwen generate_structured call per task, existing B2 schema/system prompt and allowed E1 only. Missing observations null; invalid or errored outputs have no predicted verdict, retrieval calls zero; provided E1 distinct from retrieved evidence.
- scripts/run_source_only_pilot.py sets HF offline flags before HF imports, --check/default read-only. --freeze requires --approve-freeze plus exact SHA; --execute requires --authorize-inference plus exact SHA and present identical frozen protocol. No implicit freeze and only Qwen. With offline flags set, future model load requires locally cached weights, no download fallback. Neither freeze nor execute was run against actual directory.
- src/evaluation/source_only.py and scripts/evaluate_source_only_pilot.py: require complete journal and exact frozen inputs; align official gold, use shared classification/resources/reliability, paired correctness with original Qwen B2 and separate neutral E1 structural citation counts. Retrieval ranking/source recovery N/A. Explicit --write-report exclusively creates report and manifest, future actual artifact only. Tests exercised evaluator with fake outputs in temporary directory; no scientific source-only results.
- tests/test_source_only.py: 19 focused cases for pinned equivalence, prompts, freeze/authorization, complete/failed/malformed outputs, resume, provenance/config drift, locks, corrupt/duplicate/mismatched events, alignment/resources/citation/paired evaluation, artifact hashes and exclusive write.
- notebooks/07_error_analysis.py: E8/E9 only, E1–E7 unchanged. docs/research/CONTEXT_CHECKPOINT.md and ROADMAP.md current evidence; bridge status, scoped patch and append-only log. Existing prior matched diff preserved as .ai-bridge/matched-finalization-implementation-diff.patch. No existing shared matched source code, README or frozen artifacts edited.

## Commands and results

Run from repository root in PowerShell. For pytest and replay, use these offline flags and workspace cache before imports:

```powershell
$env:HF_DATASETS_CACHE=Join-Path $PWD '.venv/matched-audit-datasets'
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
```

| Command | Result | Exit |
|---|---|---:|
| `.venv/Scripts/python.exe -m pytest -q --tb=short tests/test_source_only.py` | 19 passed, 9.07s | 0 |
| `.venv/Scripts/python.exe -m pytest -q --tb=short` | 335 passed, 62.33s | 0 |
| `.venv/Scripts/python.exe -m ruff check src/verification/source_only_protocol.py src/verification/source_only_runner.py src/evaluation/source_only.py scripts/run_source_only_pilot.py scripts/evaluate_source_only_pilot.py tests/test_source_only.py` | PASS | 0 |
| `.venv/Scripts/python.exe -m marimo check --strict notebooks/07_error_analysis.py notebooks/06_evaluation.py` | PASS | 0 |
| `.venv/Scripts/python.exe -m scripts.run_source_only_pilot --check` | PASS; 30 tasks, three hashes exact; read-only | 0 |
| Original and refactored guarded E1–E9 replay (below) | PASS both; E8 identical counts, three hashes, candidate bytes | 0 |
| Guarded historical/matched notebook replay (below) | PASS; all seven equivalence/integrity flags true | 0 |
| Artifact audit and Git diffs (below) | PASS | 0 |

Full and focused tests show two Pandas4Warning from unchanged shared parent select_pilot helper (matched_protocol.py:92); E8's own warning corrected. Marimo warns about denied user config, static and runtime exit 0. The new cache-backed tests require the two offline flags before dataset imports (otherwise they skip rather than try network); explicit offline verification with missing cache fails closed.

### Exact original/refactored notebook replay

```powershell
$env:HF_DATASETS_CACHE=Join-Path $PWD '.venv/matched-audit-datasets'
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
@'
import contextlib,io,runpy,socket,hashlib
from pathlib import Path
from llm.qwen_client import QwenClient
from llm.gemini_client import GeminiClient
from retrieval.bm25 import BM25Retriever
def blocked(*args,**kwargs):
    raise AssertionError("Network, model load, inference and retrieval blocked")
socket.create_connection=socket.socket.connect=socket.socket.connect_ex=blocked
QwenClient.load=QwenClient._generate=GeminiClient._generate=BM25Retriever.retrieve=blocked
with contextlib.redirect_stdout(io.StringIO()) as output:
    _,d=runpy.run_path("notebooks/07_error_analysis.py")["app"].run()
p=d["oracle_protocol"]
print(d["oracle_protocol_sha256"],p["source_mapping_sha256"],p["task_payload_sha256"])
assert d["oracle_protocol_sha256"]=="2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a"
assert p["source_mapping_sha256"]=="416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1"
assert p["task_payload_sha256"]=="c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3"
assert d["canonical_bytes"](p)==Path("experiments/results/error_analysis/source_only_dev_pilot_v1/protocol_candidate.json").read_bytes()
print("All three hashes and candidate bytes match")
print(d["oracle_preflight"].to_string(index=False))
'@ | .venv/Scripts/python.exe -
exit $LASTEXITCODE
```

### Exact guarded historical/matched replay

```powershell
$env:HF_DATASETS_CACHE=Join-Path $PWD '.venv/matched-audit-datasets'
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
@'
import contextlib,io,runpy,socket
from llm.qwen_client import QwenClient
from llm.gemini_client import GeminiClient
from retrieval.bm25 import BM25Retriever
def blocked(*args,**kwargs):
    raise AssertionError("Network, model load, inference and retrieval blocked")
socket.create_connection=socket.socket.connect=socket.socket.connect_ex=blocked
QwenClient.load=QwenClient._generate=GeminiClient._generate=BM25Retriever.retrieve=blocked
with contextlib.redirect_stdout(io.StringIO()):
    _,d=runpy.run_path("notebooks/06_evaluation.py")["app"].run()
for name in ("classification_equivalence_passed","retrieval_equivalence_passed","resource_equivalence_passed",
             "unified_equivalence_passed","unified_integrity_passed","matched_protocol_frozen","matched_evaluation_equivalence_passed"):
    assert d[name] is True,name
    print(name,d[name])
'@ | .venv/Scripts/python.exe -
exit $LASTEXITCODE
```

### Exact artifact and diff audit

```powershell
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
@'
import hashlib,json
from pathlib import Path
from evaluation.matched import artifact_references
from evaluation.reporting import serialize_evaluation_report
from verification.source_only_protocol import verify_parent
root=Path.cwd()
assert len(artifact_references(root))==6
verify_parent(root)
p=root/"experiments/results/error_analysis/source_only_dev_pilot_v1"
expected={
 p/"protocol_candidate.json":(2751,"2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a"),
 root/"data/annotations/matched_dev_pilot_v1_error_review_draft.csv":(None,"3fd963df12779a040db1b104b4683033b690f50529a9b0d0544124545d6043e6"),
 root/"experiments/results/error_analysis/matched_dev_pilot_v1/e7_case_export.txt":(15306,"e12b3a769d969414b250912e85b88d0a15c56e526a99e5f2535e0e081a6d120d"),
}
for path,(size,digest) in expected.items():
    raw=path.read_bytes()
    assert size is None or len(raw)==size
    assert hashlib.sha256(raw).hexdigest()==digest,path
    print(path.name,len(raw),digest)
assert sorted(x.name for x in p.iterdir())==["protocol_candidate.json"]
print("No official protocol, journal, report or manifest: PASS")
hist=root/"experiments/results/evaluation/historical_dev_pilot_v1"
m=json.loads((hist/"manifest.json").read_bytes())
for entries,count,canonical in [(m["historical_artifacts"],9,False),(m["historical_canonical_json_digests"],3,True),(m["reports"].values(),4,False)]:
    assert len(entries)==count
    for entry in entries:
        path=root/entry["path"] if "path" in entry else hist/entry["filename"]
        data=path.read_bytes()
        if "size_bytes" in entry: assert len(data)==entry["size_bytes"]
        if canonical: data=serialize_evaluation_report(json.loads(data))
        assert hashlib.sha256(data).hexdigest()==entry["sha256"],path
    print(count,"canonical" if canonical else "raw","historical hashes: PASS")
marker=b"@app.cell\ndef _(analysis_rows, documents, pd, pilot_gold, protocol):"
old=(root/".venv/source-only-review-before/07_error_analysis.py").read_bytes()
new=(root/"notebooks/07_error_analysis.py").read_bytes()
assert old.split(marker)[0]==new.split(marker)[0]
assert old.count(b"@app.cell")==new.count(b"@app.cell")==9
print("E1-E7 exact bytes preserved; 9 cells: PASS")
'@ | .venv/Scripts/python.exe -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --exit-code f5b52d1 -- experiments/results/matched src/verification/matched_runner.py src/verification/matched_protocol.py notebooks/06_evaluation.py pyproject.toml uv.lock
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --exit-code 3bf043c -- experiments/results/b1 experiments/results/b2 experiments/results/evaluation
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --check
exit $LASTEXITCODE
```

Verified unchanged: 6 matched original file hashes and matched manifest; 9 historical raw, 3 historic canonical JSON and 4 frozen historical reports; parent protocol 2587 bytes cd442021c37ee683506c608fad73561cb4ca2f1a31f86cfeccaf2c1a9aba6807; parent journal 296993 bytes 4f25d0c49680e6f516fc129d48c36501abcf17680b41f1455c2d2c2f579c991c; parent Qwen B2 report 248b93ee9dd4cea04b494194234d92276c42da32dfdb2f5b6e33868506c36065. Annotation CSV 6486 bytes 3fd963df12779a040db1b104b4683033b690f50529a9b0d0544124545d6043e6; E7 export 15306 bytes e12b3a769d969414b250912e85b88d0a15c56e526a99e5f2535e0e081a6d120d. Source-only directory contains only protocol_candidate.json. Git diff versus f5b52d1 empty for matched artifacts/shared runner/protocol/notebook 06/dependencies; historical diff versus 3bf043c empty. Diff --check exit 0 with LF/CRLF warning for notebook.

## Limitations and review gate

PASS offline implementation, independent candidate reproduction, fake-client tests, static/replay, integrity. NOT RUN live Qwen/GPU or actual source-only execution/evaluation; no runtime session metadata or scientific results fabricated. Source-only is dataset-associated evidence diagnostic, not an end-to-end retrieval approach, upper bound or causal attribution. Source text sufficiency and selected-case human review are separate; frozen official gold retained. Local journal and remote/model computation cannot guarantee exactly-once across arbitrary failures; unmatched started task requires manual review. Report write interruption could leave an exclusive partial pair requiring manual review; no automatic overwrite. Runtime identity check records observed environment and hashes; it cannot prove hardware determinism. Exact Molab notebook export and understanding gate pending. Wait for independent ChatGPT audit, then researcher decision on explicit freeze and commit; separately authorize real Qwen GPU execution after approved snapshot and verified cache. No phase closure.


## 2026-12-19 independent audit correction — supersedes the prior offline implementation status

**PASS correction and offline verification; HOLD official freeze and real execution pending independent re-review and researcher approval.** HEAD f5b52d1. Original independent review reported 337 passed and 2 strict XFAIL reproduced deficiencies. Both probes now pass as ordinary regression tests; original review retained unchanged.

### Blocking issue resolved

- `src/verification/source_only_runner.py` validates both observed actual_model and model_revision against the frozen Qwen model/revision, in addition to requested_model. For ok, invalid_output, empty_response and incomplete, both actual pinned identities are required because the real loaded Qwen client records them before generation. For error, null identity remains allowed; every non-null identity must match. No identity fields fabricated on failures.
- Validation occurs in _attempt before writing a terminal event and in read_journal while validating all terminal results. A bad return leaves a durable started event; resume rejects the ambiguous request, no retry. A tampered event with a recomputed canonical checksum is also rejected by journal replay and the evaluator before report creation. Protocol and shared matched runner/client unchanged.
- `tests/test_source_only.py` fake successful generation now represents both pinned fields; genuine fake error remains null. Added 28 regression cases: 16 completed-generation status/identity pairs (also accept valid identity), 2 error contradictions with observed/unknown positives, 4 runner boundary bad-success cases, 6 recomputed-checksum replay/evaluator rejections including contradictory error records. Existing valid-run test asserts correct observed success fields and null error metadata. Source-only suite now 47 cases.
- `.ai-bridge/test_source_only_independent_audit.py`: removed former strict xfail marker; kept historical review file unchanged; corrected import order without moving offline flags.
- `src/evaluation/source_only.py`: clarified lower-level evaluator expects verified gold from prepare_candidate; it checks order alone, caller checks pinned dataset and fingerprints.
- Research checkpoint and roadmap reflect pending independent re-review. Review patch is scoped to this correction against the pre-correction file copies; previous source-only implementation diff preserved as .ai-bridge/source-only-initial-implementation-diff.patch.

### Exact commands and executed results

Repository root, PowerShell with pinned cache and offline flags set before imports:

```powershell
$env:HF_DATASETS_CACHE=Join-Path $PWD '.venv/matched-audit-datasets'
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
```

| Command | Result | Exit |
|---|---|---:|
| `.venv/Scripts/python.exe -m pytest -q --tb=short -rx -p no:cacheprovider .ai-bridge/test_source_only_independent_audit.py tests/test_source_only.py` | 51 passed, 8 warnings in 20.34s | 0 |
| `.venv/Scripts/python.exe -m pytest -q --tb=short -rx -p no:cacheprovider .ai-bridge/test_source_only_independent_audit.py tests` | 367 passed, 8 warnings in 70.41s; zero xfails/skips | 0 |
| `.venv/Scripts/python.exe -m marimo check --strict notebooks/07_error_analysis.py notebooks/06_evaluation.py` | PASS; Marimo user config access warning | 0 |
| `.venv/Scripts/python.exe -m ruff check src/verification/source_only_protocol.py src/verification/source_only_runner.py src/evaluation/source_only.py scripts/run_source_only_pilot.py scripts/evaluate_source_only_pilot.py tests/test_source_only.py .ai-bridge/test_source_only_independent_audit.py` | PASS (independent probe import order corrected) | 0 |
| `.venv/Scripts/python.exe -m scripts.run_source_only_pilot --check` | PASS; read-only, 30 tasks, all 3 hashes | 0 |
| Standalone guarded notebook replay below | PASS; E8 and hashes exact, all seven parent flags true | 0 |
| Artifact and Git diff audit below | PASS | 0 |

All eight pytest warnings are the existing Pandas4Warning in unchanged matched_protocol.py:92. Independent audit test is included in both commands and also runs guarded notebook replays. Prior independent xfail count remains historical rather than an accepted result.

Standalone guarded replay command (network, retrieval, model loading and inference forbidden):
```powershell
$env:HF_DATASETS_CACHE=Join-Path $PWD '.venv/matched-audit-datasets'
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
@'
import contextlib,io,runpy,socket
from pathlib import Path
from llm.qwen_client import QwenClient
from llm.gemini_client import GeminiClient
from retrieval.bm25 import BM25Retriever
from verification.source_only_protocol import ARTIFACT_DIR,CANDIDATE_SHA256,MAPPING_SHA256,PAYLOAD_SHA256
from verification.matched_protocol import canonical_bytes,sha256
def blocked(*args,**kwargs):
    raise AssertionError("Network, model load, inference and retrieval forbidden")
socket.create_connection=socket.socket.connect=socket.socket.connect_ex=blocked
QwenClient.load=QwenClient._generate=GeminiClient._generate=BM25Retriever.retrieve=blocked
with contextlib.redirect_stdout(io.StringIO()):
    _,source=runpy.run_path("notebooks/07_error_analysis.py")["app"].run()
    _,parent=runpy.run_path("notebooks/06_evaluation.py")["app"].run()
protocol=source["oracle_protocol"]
assert sha256(canonical_bytes(source["oracle_tasks"]))==PAYLOAD_SHA256
assert protocol["source_mapping_sha256"]==MAPPING_SHA256
assert sha256(canonical_bytes(protocol))==CANDIDATE_SHA256
assert canonical_bytes(protocol)==(Path(ARTIFACT_DIR)/"protocol_candidate.json").read_bytes()
gold=source["pilot_gold"]
assert sha256(canonical_bytes(gold[["record_id","source_document_id"]].to_dict("records")))==MAPPING_SHA256
preflight=source["oracle_preflight"]
counts=(len(preflight),int(preflight["source_only_eligible"].sum()),int(preflight["source_rank"].eq(1).sum()),
        int(preflight["source_rank"].between(2,5).sum()),int(preflight["source_rank"].isna().sum()),
        int(preflight["b2_valid"].sum()),int(preflight["b2_correct"].sum()))
assert counts==(30,30,22,7,1,30,23)
print("E8 planned/available/rank1/rank2-5/miss/B2-valid/B2-correct:",counts)
print("E9 mapping",MAPPING_SHA256,"payload",PAYLOAD_SHA256,"candidate",CANDIDATE_SHA256)
for name in ("classification_equivalence_passed","retrieval_equivalence_passed",
             "resource_equivalence_passed","unified_equivalence_passed","unified_integrity_passed",
             "matched_protocol_frozen","matched_evaluation_equivalence_passed"):
    assert parent[name] is True,name
    print(name,parent[name])
'@ | .venv/Scripts/python.exe -
exit $LASTEXITCODE
```

Output: E8 (planned, available, rank1, rank2–5, miss, B2 valid, B2 correct) = (30,30,22,7,1,30,23).
Mapping SHA-256 416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1; payload SHA-256 c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3; candidate SHA-256 2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a; exact 2751 bytes. classification_equivalence_passed, retrieval_equivalence_passed, resource_equivalence_passed, unified_equivalence_passed, unified_integrity_passed, matched_protocol_frozen, matched_evaluation_equivalence_passed all True.

Exact artifact/diff audit:
```powershell
$env:PYTHONPATH='src;.'
$env:PYTHONIOENCODING='utf-8'
@'
import hashlib,json
from pathlib import Path
from evaluation.matched import artifact_references
from evaluation.reporting import serialize_evaluation_report
from verification.source_only_protocol import verify_parent
root=Path.cwd()
assert len(artifact_references(root))==6
verify_parent(root)
p=root/"experiments/results/error_analysis/source_only_dev_pilot_v1"
expected={
 p/"protocol_candidate.json":(2751,"2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a"),
 root/"data/annotations/matched_dev_pilot_v1_error_review_draft.csv":(6486,"3fd963df12779a040db1b104b4683033b690f50529a9b0d0544124545d6043e6"),
 root/"experiments/results/error_analysis/matched_dev_pilot_v1/e7_case_export.txt":(15306,"e12b3a769d969414b250912e85b88d0a15c56e526a99e5f2535e0e081a6d120d"),
}
for path,(size,digest) in expected.items():
    raw=path.read_bytes()
    assert len(raw)==size and hashlib.sha256(raw).hexdigest()==digest,path
    print(path.name,len(raw),digest)
assert sorted(x.name for x in p.iterdir())==["protocol_candidate.json"]
print("Candidate only; no official protocol, journal, report or manifest")
hist=root/"experiments/results/evaluation/historical_dev_pilot_v1"
m=json.loads((hist/"manifest.json").read_bytes())
for entries,count,canonical in [(m["historical_artifacts"],9,False),(m["historical_canonical_json_digests"],3,True),(m["reports"].values(),4,False)]:
    assert len(entries)==count
    for entry in entries:
        path=root/entry["path"] if "path" in entry else hist/entry["filename"]
        data=path.read_bytes()
        if "size_bytes" in entry: assert len(data)==entry["size_bytes"]
        if canonical: data=serialize_evaluation_report(json.loads(data))
        assert hashlib.sha256(data).hexdigest()==entry["sha256"],path
    print(count,"canonical" if canonical else "raw","historical hashes PASS")
old=(root/".venv/source-only-review-before/07_error_analysis.py").read_bytes()
assert hashlib.sha256(old).hexdigest()=="0bef4f1f7a7d42ef34e7cca0621ebd217be2eadc25772fc6215cd32aa5b2f41b"
new=(root/"notebooks/07_error_analysis.py").read_bytes()
marker=b"@app.cell\ndef _(analysis_rows, documents, pd, pilot_gold, protocol):"
assert old.split(marker)[0]==new.split(marker)[0]
assert old.count(b"@app.cell")==new.count(b"@app.cell")==9
print("E1-E7 exact bytes preserved; 9 cells; six matched refs and manifest PASS")
'@ | .venv/Scripts/python.exe -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --exit-code f5b52d1 -- experiments/results/matched src/verification/matched_runner.py src/verification/matched_protocol.py notebooks/06_evaluation.py pyproject.toml uv.lock
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --exit-code 3bf043c -- experiments/results/b1 experiments/results/b2 experiments/results/evaluation
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --check
exit $LASTEXITCODE
```

Output: candidate 2751 bytes and pinned SHA matched; annotation CSV 6486 bytes SHA 3fd963df12779a040db1b104b4683033b690f50529a9b0d0544124545d6043e6; E7 export 15306 bytes SHA e12b3a769d969414b250912e85b88d0a15c56e526a99e5f2535e0e081a6d120d. All six matched raw refs and parent manifest verified; 9 historical raw, 3 canonical JSON, 4 report hashes matched. Git diffs against f5b52d1 for matched artifacts/shared runner/protocol/notebook 06/dependencies and 3bf043c for historical files empty. E1–E7 exact local bytes preserved, 9 cells. Source-only directory only protocol_candidate.json. Git diff --check exit 0, LF/CRLF warning only.

### Remaining review gates / limitations

- PASS blocking identity defect correction, ordinary former XFAIL probes, full offline suite and integrity. NOT RUN actual Qwen inference/evaluation or official freeze. Fake-client artifacts in temporary test directories only. No API calls, model downloads, real model load, staging or commit.
- Resume source/runtime comparison still occurs after prepare_session (as noted by independent audit); mismatch stops before any generation, but can waste loading effort after explicit authorization. No runner redesign undertaken for this nonblocking issue.
- Lower-level evaluator requires caller-supplied verified gold; CLI uses prepare_candidate. Actual runtime/source snapshot/cache verification and human understanding gate remain pending. Exact Molab cell source equivalence remains unverified. Source-only diagnostic is descriptive, not an end-to-end baseline/upper bound or isolated causal estimate. Wait for independent re-review and separate researcher approval for freeze/commit and future live execution. No phase closure.
