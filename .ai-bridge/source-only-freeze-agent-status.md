# Official source-only protocol freeze — Codex self-audit (19 Dec 2026)

**PASS official freeze and local integrity; awaiting independent ChatGPT review. Phase 1.6.7 remains OPEN.** HEAD f5b52d16e86602b62016df261b060367b2bfc1b5, pre-existing dirty/untracked work preserved.

Researcher explicitly authorized only the exact candidate freeze in the latest handoff and user request. Independent correction re-audit and source-only understanding gate previously PASS; previous CodexPro2 freeze command was BLOCKED by connector allowlist before execution. Executed approved local CLI exactly once. Precondition: candidate only, 2751 bytes and exact SHA. CLI regenerated mapping/tasks/candidate from verified pinned cached ViWikiFC revision 0089cbaac1a58458893b11c5cc067c4a37843f8c with both Hugging Face offline flags. No copying to create the official protocol; CLI exclusive freeze used.

## Exact CLI and output (exit 0)

```powershell
$p = Join-Path $PWD 'experiments/results/error_analysis/source_only_dev_pilot_v1'
$expected = '2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a'
$entries = @(Get-ChildItem -LiteralPath $p -Force)
if ($entries.Count -ne 1 -or $entries[0].Name -ne 'protocol_candidate.json' -or $entries[0].Length -ne 2751) { throw 'Unexpected diagnostic directory contents; stop' }
if ((Get-FileHash -LiteralPath $entries[0].FullName -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'Candidate hash mismatch; stop' }
$env:HF_DATASETS_CACHE = Join-Path $PWD '.venv/matched-audit-datasets'
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PYTHONPATH = 'src;.'
.venv/Scripts/python.exe -m scripts.run_source_only_pilot --freeze --approve-freeze --protocol-sha256 2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a
exit $LASTEXITCODE
```

Output:
```text
Using the latest cached version of the dataset since High-Will/ViWikiFC couldn't be found on the Hugging Face Hub (offline mode is enabled).
Found the latest cached dataset configuration 'default' at D:\NCKH\vietnamese-agentic-rag\.venv\matched-audit-datasets\High-Will___vi_wiki_fc\default\0.0.0\0089cbaac1a58458893b11c5cc067c4a37843f8c
Source mapping SHA-256: 416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1
Task payload SHA-256: c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3
Candidate protocol SHA-256: 2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a
Approved candidate frozen
```

## Post-freeze integrity (exit 0)

Directory exactly two files: protocol_candidate.json and protocol.json, each 2751 bytes, byte-for-byte equal, SHA-256 2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a. Canonical encoding and require_frozen validation PASS. Source mapping/payload hashes exact as above. Six matched artifact raw hashes and parent manifest PASS. Historical 9 raw, 3 canonical JSON, 4 reports match; E7 and annotation match 15306/6486 bytes and recorded hashes. Historical/matched Git diffs empty; staged diff empty and diff --check exit 0 (existing notebook LF/CRLF warning). No source-only journal, report, manifest, model session, or inference.

Exact audit command:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PYTHONPATH = 'src;.'
@'
import hashlib,json
from pathlib import Path
from evaluation.matched import artifact_references
from evaluation.reporting import serialize_evaluation_report
from verification.source_only_protocol import ARTIFACT_DIR,CANDIDATE_SHA256,require_frozen,verify_parent
root=Path.cwd()
directory=root/ARTIFACT_DIR
assert sorted(p.name for p in directory.iterdir())==["protocol.json","protocol_candidate.json"]
candidate=(directory/"protocol_candidate.json").read_bytes()
frozen=(directory/"protocol.json").read_bytes()
assert len(candidate)==len(frozen)==2751
assert candidate==frozen
assert hashlib.sha256(candidate).hexdigest()==hashlib.sha256(frozen).hexdigest()==CANDIDATE_SHA256
protocol=json.loads(frozen)
assert require_frozen(directory,protocol,CANDIDATE_SHA256)==candidate
assert protocol["source_mapping_sha256"]=="416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1"
assert protocol["task_payload_sha256"]=="c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3"
print("Two exact files, each 2751 bytes; canonical equality, SHA-256 and frozen validation PASS",CANDIDATE_SHA256)
assert len(artifact_references(root))==6
verify_parent(root)
print("Six matched artifact hashes and parent manifest PASS")
expected={
 "data/annotations/matched_dev_pilot_v1_error_review_draft.csv":(6486,"3fd963df12779a040db1b104b4683033b690f50529a9b0d0544124545d6043e6"),
 "experiments/results/error_analysis/matched_dev_pilot_v1/e7_case_export.txt":(15306,"e12b3a769d969414b250912e85b88d0a15c56e526a99e5f2535e0e081a6d120d"),
}
for name,(size,digest) in expected.items():
    raw=(root/name).read_bytes()
    assert len(raw)==size and hashlib.sha256(raw).hexdigest()==digest,name
    print(name,"PASS",digest)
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
'@ | .venv/Scripts/python.exe -
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --exit-code f5b52d1 -- experiments/results/matched
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --exit-code 3bf043c -- experiments/results/b1 experiments/results/b2 experiments/results/evaluation
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --cached --exit-code
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git diff --check
exit $LASTEXITCODE
```

Changed: official protocol.json only experimental artifact; checkpoint and roadmap updated; freeze-specific self-audit, agent-status, execution-log and scoped freeze review patch updated. Prior correction patch archived byte-identically. Candidate, parent results, source code, notebooks, README, tests, unrelated checkpoint work preserved. No full suite rerun in this freeze-only task (no source edits; prior independent re-audit 367 passed, zero skips/xfails); CLI and integrity checks executed now. No staging, commit, archive export, model load/download, real retrieval, network/API or GPU inference. Exact Molab notebook export unverified; no scientific source-only result. Await independent verification and separate researcher approval for commit or live execution.
