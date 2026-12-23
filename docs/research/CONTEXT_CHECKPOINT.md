# Research context checkpoint

Cập nhật 23/12/2026 (UTC+7). Project Donk CS3, Vietnamese Agentic RAG.
Xem [roadmap](ROADMAP.md), [decisions](DECISIONS.md), [workflow](WORKFLOW.md)
và [experiment versions](../experiment_versions.md).

## 1. Handoff hiện tại

- HEAD local `7f58aa81df1fe2140a1c6e279d738038992381e3` (main ahead 11, working tree dirty). Researcher exported verified Molab snapshot from this commit. Source-only inference and evaluation on Molab completed 30/30; all three uploaded result artifacts imported byte-exact. [Source-only results and reviewed cases](SOURCE_ONLY_RESULTS.md). Source-only 21/30 (70%, macro-F1 0.685567), recorded B2 23/30 (76.67%, macro-F1 0.757691). Paired counts 19/2/4/5 (both/source-only/B2/neither correct).
- Independent offline checks: 4 passed, four known parent Pandas4Warning; exact archive reconstruction, 27 session source hashes, all received artifacts, complete E1–E12 replay, four prospective Git filters verified. Four new path-specific -text rules preserve parent/new raw journal/report/manifest bytes; effective for Git archive after commit. No staging, commit, new snapshot or inference by ChatGPT.
- **Phase 1.6.7 researcher-approved closed (23/12/2026); closure commit pending researcher action.** Four new cases confirmed with refinements based on the summary table, not direct inspection of all evidence. Full case texts now in report appendix. Partial-support errors dev:939/200 (dev:200 secondary quantifier tag); absence-as-contradiction dev:854 (possible outside knowledge, not proven); disputed gold dev:997. Official labels and primary 30-case metrics unchanged. Post-hoc exclusion of dev:997: B2 22/29 (75.86%), source-only 21/29 (72.41%), paired 19/2/3/5, exact McNemar p=1.0; not a comprehensive gold correction. Frozen prompt explicitly forbids outside factual knowledge; original dataset annotation scope remains to be verified. No new Molab run needed. Researcher will commit/export personally, keeping Phase 2/3 prototypes separate.
- [Kết quả offline và Phase 2–3 dự thảo](ITERATIVE_PILOT.md). Graphify trước
  thay đổi 835 nút, 2119 cạnh. 377 tests PASS gồm replay local. B3 tăng source
  hit từ 29 lên 30 trên dev, BM25 cùng số tài liệu cũng đạt 30. B4/M1 mới có
  bộ điều phối thử với aligner giả. Chưa có accuracy mới, chưa đóng phase.
- **Phase 1.6.6 technically closed, researcher commit `f5b52d1`** sau independent
  technical review (316 tests PASS). 120 terminal tasks, journal và 4 reports
  preserved, offline reproduced, manifest frozen. Understanding gate, exact
  Molab export và scientific validity là các vấn đề riêng; không retry.
- **Phase 1.6.7 implementation history (now researcher-approved closed).** Molab E2–E5 và E7 output đã nhận, E6 case
  dev:1253 hiển thị thành công. E7 synchronized với proposed source vào notebook
  local (exact exported source chưa có); 8-case raw export preserved and checked.
  All 8 diagnostic cases human-reviewed; official frozen gold unchanged. E8
  source-only diagnostic offline preflight PASS (user-reported Molab output).
  E9 Molab PASS; Codex independently recomputed all three hashes from pinned
  cached dataset and exact canonical candidate bytes match. Source-only runner,
  read-only check, separate approval gates, evaluator and fake-client tests
  implemented; independent audit identified model-identity validation defect.
  Codex corrected the runner and replay boundary, converted both strict xfail
  probes to passing checks, and reverified 367 tests PASS, strict Marimo and
  guarded offline replay PASS. Independent ChatGPT re-audit PASS (367 tests,
  zero xfail/skips); prior provenance blocker closed. Source-only researcher
  understanding gate PASS (19/12, see item 13). Researcher explicitly approved
  exact candidate freeze (19/12, item 14). Local Codex official offline CLI
  freeze PASS and exact bytes verified (item 15): protocol.json and
  protocol_candidate.json, 2751 bytes each. At freeze time, no journal, report or manifest for
  source-only. Independent freeze review PASS (item 16). Researcher approved
  the exact 23-file pre-execution commit scope (item 17); prior pre-stage CRLF
  blocker (item 18) has an approved mitigation: four path-specific -text rules
  in .gitattributes and six CRLF-only code/docs conversions, 24-file scope
  (item 19). Commit subsequently recorded on main; researcher ran the authorized diagnostic on Molab. See current handoff and item 20 for actual results.
- Repository root `D:/NCKH/vietnamese-agentic-rag`. CodexPro2 workspace ID được
  báo cáo gần nhất `ws_e5a67738c7228ce3921cef9b`; xác nhận lại ở phiên mới.
  ZIP `vietnamese-agentic-rag-1ce963f.zip` là untracked archive của user.

## 2. Mục tiêu, giả thuyết và rủi ro

- D-CCAR: Dependency-Aware Claim Coverage-Guided Adaptive Retrieval.
- Vietnamese fact verification: SUPPORTED, REFUTED, NEI.
- D-CCAR là giả thuyết nghiên cứu, chưa chứng minh novelty hoặc hiệu quả dependency-aware retrieval.
- Sẵn sàng pivot nếu dataset/literature không hỗ trợ giả thuyết.
- Source hit không đồng nghĩa evidence sufficiency; citation validity không chứng minh factual grounding.
- Coverage là tỷ lệ requirements đã được giải quyết (supported/refuted), không phải accuracy. Với AND, một thành phần bị bác bỏ có thể đủ bác bỏ claim.
- B3 fixed iterative không mặc nhiên agentic; B4/M1 cần adaptive action selection theo state.

RQ1 (đề xuất): coverage và dependency có tăng evidence completeness so với
single-turn/fixed-iterative retrieval không? RQ2 (đề xuất): adaptive retrieval và
stopping có cải thiện accuracy–efficiency ở budget tương đương, kể cả simple
claims không? Các câu hỏi về error propagation và robustness across backbones
cần kiểm tra thực nghiệm. D-CCAR là pipeline modular, training-free.

Thiết kế khái niệm chưa triển khai: decomposition → requirement DAG → ready node
→ bridge entity có evidence → query rewrite → retrieve → align evidence → state
và coverage → verdict-aware stopping → verifier. Independent multi-fact khác
dependent multi-hop; số lượt retrieve, số documents, số requirements và hop
là các đại lượng khác nhau. Với OR/điều kiện/phủ định phức tạp cần quy tắc logic
riêng. B4/M1 cùng components và budget là hướng đối chứng dependency; hai track
ViWikiFC và dependent multi-hop dataset là đề xuất chưa duyệt. ViFactCheck là
ứng viên chưa xác minh. Chi tiết và các quyết định mở ở [DECISIONS](DECISIONS.md).

## 3. Dataset và retrieval

- Dataset `High-Will/ViWikiFC`, revision `0089cbaac1a58458893b11c5cc067c4a37843f8c`.
- Train 16738; dev 2090; test 2091; tổng 20919.
- Train-only corpus: 3812 unique sentence documents, stable IDs.
- Source availability: dev 2088/2090, test 2091/2091.
- Inference columns: `record_id`, `claim`.
- Gold columns: `record_id`, `verdict`, `source_document_id`.
- PairID chứa label information; không đưa vào inference.
- Multi-hop suitability chưa xác nhận. Pilot annotations LLM-assisted chưa human-review.
- Balanced dev pilot 30 claims, 10/class, SHA seed42:record_id.

BM25: rank-bm25 0.2.2, BM25Okapi, k1=1.5, b=0.75, epsilon=0.25, top_k=5, NFC/casefold, regex `[^\W_]+`, positive scores only, tie-break document_id ascending, empty query returns [].

Full dev Hit@1 80.38%, @3 87.99%, @5 90.14% (1884/2090), @10 92.39%. Available SUPPORTED/REFUTED Hit@5 97.35% (1322/1358); NEI 76.99%. High source hit là rủi ro đối với D-CCAR hypothesis; cần oracle/source sufficiency analysis.

Nguồn: [dataset exploration](../../experiments/results/dataset/viwikifc_dataset_exploration.json),
[BM25 cross-environment evidence](../../experiments/results/retrieval/cross_environment_comparison.txt),
[annotation draft](../../data/annotations/viwikifc_hop_pilot_draft.csv).
PairID collisions, evidence mapping và split overlap đã được khảo sát; không
coi corpus source recovery là bộ gold evidence đầy đủ.

Đã đối chiếu lại EDA report và CSV ngày 18/12. EDA hop pilot M001–M030 là
pilot riêng với matched workload SHA-ranked. Draft có 4 A, 8 B, 0 C, 0 D,
18 UNCERTAIN; 30/30 review_status=pending, chưa kiểm chứng dependent hops
trên toàn corpus. Không dùng phân bố draft làm ground truth. So với train,
dev có 21 exact claims và 14 exact claim–evidence–verdict overlaps; test có
16 exact claims và 9 exact claim–evidence–verdict overlaps. Dev/test không
trùng exact claims. Official test giữ nguyên; phương án sensitivity analysis
loại 9 labeled overlaps (2082 records) hoặc 16 claim overlaps (2075 records)
là đề xuất cũ chưa chạy. Không dùng test tune prompt, K hoặc method.
Dataset report ghi paper-reported total 20916, actual 20919; chưa giải thích
chênh lệch 3 records, giữ nguyên dataset.

## 4. Baselines và historical results

B0 majority class; B1 Direct LLM; B2 Naive RAG; B3 Fixed Iterative RAG; B4 CCAR; M1 D-CCAR. B3/B4/M1 có nguyên mẫu offline, chưa có kết quả phân loại.

| Historical pilot | Correct/planned | Valid | Planned accuracy | Valid-only macro-F1 |
|---|---:|---:|---:|---:|
| B1 Gemini | 18/30 | 30 | 60.00% | 0.578656 |
| B1 Qwen | 13/30 | 29 | 43.33% | 0.444042 |
| B2 Gemini | 22/30 | 30 | 73.33% | 0.711111 |
| B2 Qwen | 23/30 | 30 | 76.67% | 0.757691 |

B1 Qwen valid-only accuracy 13/29 = 44.83%. B0 official test accuracy 33.8594%, macro-F1 16.8632%; không so sánh trực tiếp với balanced dev pilot.

Historical B1/B2 model configurations không hoàn toàn matched: Gemini B1 temperature 1 vs B2 omitted; Qwen B1 do_sample omitted vs B2 true, cap 256 vs 512. Metadata omission không chứng minh greedy decoding. Historical differences không phải causal effect riêng của retrieval. N=30 preliminary development pilot, không formal benchmark hoặc model ranking.

Historical totals: 120 pairs, 123 attempts, 119 final valid, 76 correct, 4 failed attempts, 3 recovered, 1 unresolved, 7 sessions. B2 source hits 29/30 mỗi provider; MRR@5 0.8333. Shared B2 errors: dev:723, dev:354, dev:1016, dev:532, dev:239. Paired B2: both correct 20, Gemini only 2, Qwen only 3, both wrong 5.

Nguồn frozen: [historical manifest](../../experiments/results/evaluation/historical_dev_pilot_v1/manifest.json).
B1 recovered raw files và giới hạn provenance được lưu tại [RECOVERY_NOTES](../../RECOVERY_NOTES.md).
Historical results là reported measurements từ artifacts, không có inference mới.

## 5. Evaluation framework

`src/evaluation/`: classification_metrics.py, retrieval_metrics.py, citation_metrics.py, diagnostics.py, resource_metrics.py, reliability_metrics.py, reporting.py.

- Primary `correct_over_planned = correct_predictions / planned`.
- Secondary `valid_only_accuracy = correct_predictions / valid_predictions`, `valid_only_macro_f1`, resources, reliability.
- Fixed label order SUPPORTED, REFUTED, NEI.
- Failure không phải NEI. Missing tokens không phải zero. Không có valid predictions thì valid-only rates None.
- `select_first_valid(attempts)` yêu cầu chronological attempt_index globally unique trong experiment; chọn first valid, nếu không có chọn first failure.
- `evaluate_classification(gold, selected)` left alignment one-to-one.
- `evaluate_retrieval_observations(gold_records, observations, retrieval_depth=..., cutoffs=...)`: missing row unobserved, [] observed; ordered unique retrieved IDs.
- `evaluate_citations(gold_records, selected)` kiểm tra evidence IDs và source citation, không chứng minh grounding.
- `diagnose_retrieval_classification(classification_rows, retrieval_rows)` observational hit/miss vs correct/incorrect.
- `evaluate_resources(attempts)`, `summarize_latency_distribution(values)`, `evaluate_session_resources(sessions)`, `evaluate_reliability(gold, attempts)`.
- Unified report schema 1.1, canonical JSON sorted keys, compact separators, ensure_ascii=False, allow_nan=False, UTF-8.

Frozen reports: `experiments/results/evaluation/historical_dev_pilot_v1/` (manifest.json và b1_gemini.json, b1_qwen.json, b2_gemini.json, b2_qwen.json). Phase 1.6.5.6 đã ghi nhận 285 tests PASS và offline reproduction.

## 6. Frozen matched protocol

Artifact: `experiments/results/matched/matched_dev_pilot_v1/protocol.json`.

- protocol_version 1.0; experiment_id matched_dev_pilot_v1; result_status preliminary_pilot_only.
- Size 2587 bytes, SHA-256 `cd442021c37ee683506c608fad73561cb4ca2f1a31f86cfeccaf2c1a9aba6807`.
- Pilot fingerprint `b597bd8e864056d61081aa94b43cbb72441d7a829dc2cb0e62c9db3436635586`.
- Split dev, 30 ordered IDs, 4 provider/method combinations, 120 planned generation calls, 60 planned retrieval calls.

```json
["dev:1970","dev:1253","dev:2029","dev:784","dev:939","dev:1816","dev:997","dev:723","dev:1105","dev:537","dev:925","dev:1377","dev:1285","dev:354","dev:854","dev:1715","dev:156","dev:200","dev:1016","dev:1567","dev:1886","dev:532","dev:1719","dev:1674","dev:1494","dev:239","dev:1872","dev:597","dev:1456","dev:1671"]
```

Dataset fingerprints:

```text
dev_inference_inputs 103697b11a0d7f0bce5c2d1e779662e503e1139f4fc80a8008982e19c5bf3dbe
dev_gold_records 960d381283de67d7710028f82e5edc68027f1bc313796656f80e4e9827794c12
retrieval_documents 70aa253fd0b10b6e58009f4e215e6f11c7d2255d679c86fbc2a2bbd6cff6ca90
test_manifest 25feb6df97982c70d8a2a7cbe7abc67681112c4823bc3c8ba7b7e2af7d1dbc66
```

Qwen:

```python
model = "Qwen/Qwen3-8B"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
device = "cuda:0"
dtype = "bfloat16"
enable_thinking = False
do_sample = True
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0.0
seed = 42
max_new_tokens = 512
```

Seed reset trước mỗi generation. Pinned model/tokenizer revision, CUDA BF16, không fallback.

Gemini:

```python
model = "gemini-3.5-flash-lite"
thinking_level = "minimal"
max_output_tokens = 1024
timeout_ms = 60000
max_attempts = 1
grounding = False
```

Developer API, include_thoughts=False; temperature/top_p/top_k/seed omitted. Actual model version recorded, alias không pinned.

Prompt identities:

```text
B1 b1_zero_shot_v1
6a5765d4a6b327f31c560d2ff0d1a35d93395e59aabc816030e97248d51cf933
B2 b2_evidence_grounded_v1
3690fbba6230efd79aa98d1371ca96f638c3c0c138974b43f21b35f8b1b24330
```

Execution policy: Qwen first (indices 1–60), Gemini second (61–120); frozen claim order; even zero-based claim index B1/B2, odd B2/B1; one attempt per task, no automatic retry, preserve failures, paired by record_id. B1 retrieval disabled; B2 BM25 top5. Different prompts/schemas mean matched pipeline comparison, not isolated retrieval causality.

Canonical artifact: [protocol.json](../../experiments/results/matched/matched_dev_pilot_v1/protocol.json).
Formal test protocol, sample size, budget, ablations và quotas chưa freeze.

## 7. Implementation và provenance

- [Dataset loader](../../src/evaluation/dataset.py), [BM25](../../src/retrieval/bm25.py),
  [LLM contract](../../src/llm/base.py), [schemas](../../src/llm/schemas.py),
  [Qwen](../../src/llm/qwen_client.py), [Gemini](../../src/llm/gemini_client.py).
  `LLMClient.generate_structured()`, `generate_text()`, `configuration()`;
  `InferenceResult.to_dict()` giữ status, parsed, raw, actual model, token counts,
  latency và error. B1 DirectVerificationResult, B2 VerificationResult.
- [B1](../../src/verification/direct_llm.py) `predict_direct()`,
  [B2](../../src/verification/naive_rag.py) `predict_naive_rag()` tái sử dụng client
  và retriever. [Evaluation notebook](../../notebooks/06_evaluation.py) có 80 cells,
  58 historical + 16 matched preflight + 6 offline finalization cells; M16 chỉ đọc protocol.
  M17–M21 tích hợp chức năng từ output/journal/report Molab; exact exported source chưa có.
  [Protocol helpers](../../src/verification/matched_protocol.py): load_protocol,
  validate_protocol, verify_dataset, build_verified_retriever, select_pilot,
  verify_pilot, configured_client, execution_schedule.
- [Offline matched evaluator](../../src/evaluation/matched.py) và
  [entrypoint](../../scripts/evaluate_matched_pilot.py) dùng shared metrics,
  verify raw hashes, complete schedule, sessions và frozen report equivalence.
  [Manifest](../../experiments/results/matched/matched_dev_pilot_v1/manifest.json)
  giữ raw artifact references, execution totals, paired results và limitations;
  local replay provenance riêng trong reports in memory và CLI output.
- [Runner](../../src/verification/matched_runner.py) `run_matched()` và
  [entrypoint](../../scripts/run_matched_pilot.py) yêu cầu explicit authorization.
  Journal `execution.jsonl`, lock `execution.lock`; checksummed session/started/
  terminal events, flush/fsync; started trước inference, bỏ qua terminal kể cả
  failures, dừng khi có ambiguous start, duplicate hoặc corrupt/truncated journal.
  Resume cùng provider yêu cầu source file hashes, Python/platform/package versions,
  GPU profile và frozen client config khớp session đầu; Qwen/Gemini có thể khác
  runtime. Git dirty state và model loading time có thể thay đổi. Exactly-once
  remote execution không được đảm bảo qua mọi sự cố.
- B1 retrieval_calls=0, retrieval_successful_calls=0, retrieved_ids/documents=None,
  retrieval metrics N/A. Missing token counts giữ None. Khi đánh giá resources,
  flatten terminal events theo provider/method và dùng execution_index làm
  chronological attempt_index. B2 retains retrieved order.
- Python 3.13.11, uv lockfile; Gemini SDK 2.31.0. Qwen Linux-only extra
  torch 2.11.0+cu130, transformers 5.20.1, accelerate 1.16.0,
  huggingface-hub 2.2.0 và safetensors 0.8.0. Phiên bản thực chạy phải ghi lại;
  xem [project configuration](../../pyproject.toml) và experiment versions.
- [B3 notebook](../../notebooks/04_iterative_rag.py), [D-CCAR notebook](../../notebooks/05_d_ccar.py)
  hiện rỗng; [error analysis notebook](../../notebooks/07_error_analysis.py)
  đã có E1–E12; replay completed source-only artifacts locally PASS. Exact earlier Molab notebook source export remains unavailable.
  [Literature matrix](../literature_matrix.md) và [research report](../research_report.md)
  hiện rỗng. Không coi placeholder là implementation.

## 8. Audit evidence và limitations

| Check | Evidence / status |
|---|---|
| Final correction Codex (18/12, trước commit e5d02a7) | PASS, `.venv/Scripts/python.exe -m pytest -q --tb=short`, 304 passed in 72.63s, exit 0 |
| Independent ChatGPT audit được báo cáo trong Lesson 5 | PASS, `pytest -q -p no:cacheprovider`, 304 passed in 73.39s, exit 0 |
| Codex strict Marimo | PASS, `.venv/Scripts/python.exe -m marimo check --strict notebooks/06_evaluation.py`, exit 0, user-config access warning |
| Codex offline replay | PASS, `runpy.run_path("notebooks/06_evaluation.py")["app"].run()`, exit 0; HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1, cached pinned dataset, network/generation/Qwen load blocked |
| Replay flags | classification_equivalence_passed, retrieval_equivalence_passed, resource_equivalence_passed, unified_equivalence_passed, unified_integrity_passed, matched_protocol_frozen đều True |
| ChatGPT independent strict/replay | BLOCKED trước đó bởi CodexPro2 allowlist; Codex thực thi riêng thành công, không coi đây là independent ChatGPT run |
| Hash audit 18/12 tại e5d02a7 | PASS, trực tiếp đọc 9 raw historical artifacts, 3 canonical JSON, 4 frozen reports, protocol 2587 bytes và SHA-256 theo trên; Git diff artifacts với 3bf043c exit 0 |
| Molab M1–M16 | Runtime PASS theo user/lesson checkpoint; 16 cells đã sync/refactor, exact original exported cell source không đầy đủ nên byte identity chưa xác minh |
| Finalization focused tests | PASS, `.venv/Scripts/python.exe -m pytest -q --tb=short tests/test_matched_evaluation.py`, 12 passed in 4.87s, exit 0 |
| Finalization full suite | PASS, `.venv/Scripts/python.exe -m pytest -q --tb=short`, 316 passed in 54.67s, exit 0 |
| Finalization Marimo | PASS, strict check evaluation notebook, exit 0; user-config access warning |
| Finalization guarded offline notebook replay | PASS, all four historical equivalence flags, unified_integrity_passed, matched_protocol_frozen, matched_evaluation_equivalence_passed True; network, retrieval, generation and model loading blocked |
| Offline matched CLI | PASS, `.venv/Scripts/python.exe -m scripts.evaluate_matched_pilot`, exit 0; all four reports metrics/metadata and manifest matched |
| Matched live inference/evaluation | PASS về artifact completion: 242 events, 120 terminal, 86 valid, 52 correct, 34 failures; bốn report Molab preserved, offline metrics reproduced. Independent technical review accepted; researcher commit f5b52d1, technically closed |

### Matched pilot results (preliminary)

| Provider/method | Correct/planned | Valid | Valid-only accuracy | Valid-only macro-F1 |
|---|---:|---:|---:|---:|
| Qwen B1 | 13/30 | 29 | 0.448276 | 0.444042 |
| Qwen B2 | 23/30 | 30 | 0.766667 | 0.757691 |
| Gemini B1 | 6/30 | 12 | 0.500000 | 0.409091 |
| Gemini B2 | 10/30 | 15 | 0.666667 | 0.662271 |

Paired both correct/B1 only/B2 only/neither over all planned: Qwen 9/4/14/3,
Gemini 3/3/7/17. Both-valid: Qwen 29 (9/4/14/2), Gemini 8 (3/0/3/2).
B2 identical retrieval context across providers for 30/30 claims, Hit@1 22/30,
Hit@3 and @5 29/30, MRR@5 0.833333. Citation contract Qwen 30/30, Gemini 15/15;
source citation 18/22, 8/9. Diagnostics Qwen B2 hit_correct=22,
hit_incorrect=7, miss_correct=1; Gemini B2 hit_correct=10, hit_incorrect=5,
unresolved=15. Qwen total token observations 8186 and 21638 (30/30 each);
Gemini 3101 (12/30), 10695 (15/30); missing failure tokens remain null.

Failures: Qwen B1 dev:532 invalid JSON, Gemini 19 HTTP 429 và 14 HTTP 503.
Gemini valid-only selection bias and model alias remain limitations. No model
ranking or isolated retrieval causality. B2 retrieval successes on failed Gemini
generation are included in retrieval metrics; citation and diagnostic inference
outcomes preserve failures. Provider-wide Qwen model load 46.30452433 seconds
remains original session metadata; per-method load/batch times null.

Canonical journal SHA-256 `4f25d0c49680e6f516fc129d48c36501abcf17680b41f1455c2d2c2f579c991c`,
296993 bytes. Qwen-only prefix 158693 bytes preserved outside repo at
`D:/NCKH/matched_dev_pilot_v1_molab_backup/execution.qwen-only.jsonl`, SHA-256
`b46db859a6983d2648d1018738a9fb2e32f3b219360c8fde8151571d2b20024e`.
Manifest SHA-256 `7988770b541abba288d1d8cbe7afb17efa53f7df89136cf2601382e7d2b514cc`.
Source export reproduced with git archive of e5d02a7; archive SHA exactly matched
recorded `ac3992ec22cc8db4a7008ec142b213d103dfdf63bc38c9842e89a13ec97836e9`,
all 22 source file hashes in each session matched archive members. ChatGPT's
independent audit located original sidecar `D:/NCKH/rag-matched-e5d02a7.manifest.json`,
SHA-256 `a7e5d11c5b0e41257af1012666daf9b2d0a5da3439b2eab5e79c413225d3fc9d`,
matching both sessions. BF16 computation learning cell output not locally supplied;
journal records verified snapshot and BF16-capable GPU, independent runtime
computation not repeated. Original reports/metadata preserved, local replay
source has separate actual HEAD/dirty state and file hashes.

## 9. Next actions và closure

1. Independent ChatGPT technical review completed: [review](../../.ai-bridge/chatgpt-review.md).
   Focused tests exit 0; full suite 316 passed in 51.43s. Strict Marimo/CLI
   independent re-execution BLOCKED by safe allowlist; Codex reported PASS.
   M17–M21 exact exported source and understanding gate remain pending.
2. Researcher committed finalization at `f5b52d1`; Phase 1.6.6 technically closed.
   No inference or retry of failed tasks. Understanding gate remains separate.
3. Phase 1.6.7 E1–E7: user-reported E2 PASS (cached pinned revision and all
   fingerprints); E3–E5 match 120 planned/86 valid/52 correct/34 failures; E6
   case dev:1253 displayed, E7 raw export 8 cases (7 Qwen B2 wrong + 1 correct
   source miss) stored at `experiments/results/error_analysis/matched_dev_pilot_v1/e7_case_export.txt`,
   15306 bytes, SHA-256 `e12b3a769d969414b250912e85b88d0a15c56e526a99e5f2535e0e081a6d120d`.
   Independent journal read: all 8 predictions/explanations/citations and 40
   evidence documents match verbatim; gold labels/source IDs/ranks match frozen
   historical diagnostics. Seven hit-source texts match rank; miss-source text
   relies on E2 dataset-verified output. No new inference/retrieval.
4. Local `notebooks/07_error_analysis.py` E7 added from proposed source; 7 cells,
   syntax/AST checked in scratch PASS, SHA-256
   `3cc49732e7dd04dc771e4f04947d259e0ee5aee73ca46f5bacd1377b323b34af`.
   Exact Molab notebook export not supplied; strict Marimo/local replay not run.
5. Draft `data/annotations/matched_dev_pilot_v1_error_review_draft.csv` holds
   source-only and retrieved-context proposed labels, candidate diagnoses, and
   rationale for 8 selected cases. Human review complete 8/8 on 19/12:
   dev:723 source/context NEI (taxonomy/exhaustiveness, disputed REFUTED);
   dev:354 source/context NEI (unspecified year; subset bound only same year);
   dev:532 source NEI/context SUPPORTED (S3626 rank 1, scope disagreement);
   dev:1253 REFUTED/REFUTED (attribute mismatch); dev:1105 NEI/NEI (modal
   necessity); dev:1016 NEI/NEI (absence of evidence misread as contradiction;
   <=5 degrees, not 10, could refute >5); dev:239 NEI/NEI (semantic relation
   mismatch); dev:1872 NEI/NEI (correct label with source miss, referent and
   citizen/future requirements unresolved; rationale incomplete, luck or safe
   default not established). Original fields unchanged, human fields separate.
   CSV SHA-256 `3fd963df12779a040db1b104b4683033b690f50529a9b0d0544124545d6043e6`.
   Dataset-label agreement 1/8 and human-context agreement 4/8 only on these
   selected diagnostic cases (7 gold errors + 1 correct miss), NOT workload
   accuracy or a revised benchmark. Four verifier errors, two annotation/scope
   ambiguities, one candidate evidence-scope disagreement, one correct/miss.
   No retrospective relabeling or rerun; assess remaining 22 if making
   workload-level conclusions.
6. E8 offline source-only eligibility preflight: user-reported Molab PASS on
   19/12, 30 planned/30 available/0 unavailable, source ranks 1:22, 2–5:7,
   miss:1, recorded Qwen B2 valid 30/correct 23. Counts match frozen data.
   E8 compared actual recorded B2 retrieval docs to verified corpus without
   inference/retrieval. Pandas4Warning for set_index(verify_integrity=True)
   is nonblocking; Codex replaced E8 checks with explicit index.is_unique and
   revalidated equivalent counts offline. E8 proposed source already local;
   exact Molab export not supplied.
7. Proposed separate source-only diagnostic `source_only_dev_pilot_v1`, Qwen
   only, same 30 ordered claims (source availability confirmed by E8 first),
   same B2 prompt/schema, pinned Qwen config/seed, one attempt per eligible
   claim. Source selection uses dataset association only in this diagnostic;
   use neutral evidence ID E1 and source text, no gold verdict, PairID, or
   gold source ID in model input. Not upper bound, not end-to-end; compare
   to frozen recorded B2 paired outcomes, note changes in context length,
   order/IDs and session, separate official scoring and human semantic review.
   New protocol/journal/manifest required before any approved inference; no
   API/GPU authorization yet. No novelty/causal claim.
8. E9 protocol candidate draft appended to `notebooks/07_error_analysis.py`:
   same 30 eligible ordered records; neutral evidence ID E1; actual model
   payload claim + one evidence text only, no gold verdict/PairID/source ID;
   source selection mapping and task payload hashes separate, ties to original
   protocol, journal and Qwen B2 report, same prompt/schema/model config.
   Canonical candidate digest printed; no files written by E9, no inference.
   Syntax/AST check in scratch PASS (9 cells, E9 dependencies, no generation,
   retrieval or write calls); notebook SHA-256
   `0bef4f1f7a7d42ef34e7cca0621ebd217be2eadc25772fc6215cd32aa5b2f41b`.
   E9 user-reported Molab PASS: 30 planned, model config/prompt match frozen
   parent, neutral E1 evidence ID; source mapping SHA-256
   `416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1`,
   task payload SHA-256 `c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3`,
   candidate SHA-256 `2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a`.
   Independent source mapping recomputed 30/30 from hash-verified historical
   record diagnostics, ordered IDs match parent. Reconstructed candidate hash
   matches exactly (preserve float min_p=0.0), conditional on Molab-reported
   task payload hash at the earlier checkpoint. Codex subsequently recomputed
   task payload and mapping independently from the pinned cached dataset;
   all three hashes and canonical candidate bytes match exactly.
   Canonical 2751-byte candidate saved at
   `experiments/results/error_analysis/source_only_dev_pilot_v1/protocol_candidate.json`
   and write SHA verified; NOT frozen protocol.json. User source export not
   supplied; strict Marimo/local replay subsequently PASS (see item 10).
9. Handoff `.ai-bridge/current-plan.md` to Codex created for offline-only
   source-only protocol equivalence, guarded runner/journal, fake-client tests,
   offline evaluator, E8/E9 refactor and self-audit. No execution launched by
   ChatGPT; require Codex output and independent audit; freeze only after human
   approval, then Git snapshot/manifest export after approved commit. Real
   Qwen GPU execution requires explicit authorization; no Gemini calls.

10. Codex offline implementation and verification (19/12, HEAD f5b52d1,
    working tree dirty): [source-only protocol](../../src/verification/source_only_protocol.py),
    [runner](../../src/verification/source_only_runner.py),
    [evaluation](../../src/evaluation/source_only.py),
    [run/check CLI](../../scripts/run_source_only_pilot.py),
    [evaluation CLI](../../scripts/evaluate_source_only_pilot.py).
    Independent pre/post notebook replay and read-only CLI check matched
    2751 bytes and all three E9 hashes. 19 fake-client tests added; full
    suite 335 passed in 62.33s exit 0. Strict Marimo notebooks 06/07 exit 0,
    guarded offline replays passed with network, retrieval, model load and
    inference blocked. E1–E7 exact local bytes and 9-cell count preserved;
    E8 warning fixed locally, shared parent helper still warns under tests.
    All six matched raw artifact refs and manifest, historical 9 raw/3
    canonical/4 report hashes, annotation CSV and E7 export verified unchanged.
    Candidate-only directory; no official protocol, journal, report, manifest,
    real model load or live diagnostic results. Fake evaluator tests use
    temporary artifacts only. Detailed [self-audit](../../.ai-bridge/source-only-agent-status.md).
    Phase 1.6.7 remains OPEN. Independent ChatGPT review then researcher decides
    whether to freeze and commit; separately authorize Qwen inference after
    approved snapshot. No Gemini route. Source-only is diagnostic, not end-to-end,
    not upper bound or causal proof. Human annotations remain separate.

11. Independent ChatGPT [review](../../.ai-bridge/source-only-chatgpt-review.md)
    conditional PASS, HOLD freeze/live execution (337 passed, 2 strict xfailed).
    Blocking defect: actual_model/model_revision not fail-closed on successful
    terminal. Codex corrected status-specific identity validation; all non-error
    statuses require exact pinned identities, errors allow unobserved nulls,
    reject contradictions. Bad return leaves ambiguous started event; replay
    and evaluator reject even with recomputed checksum. 28 focused additional
    regressions; two independent xfail probes now regular PASS. Offline combined
    focused 51 passed in 20.34s; full suite including independent probes 367
    passed, 8 existing Pandas warnings in 70.41s, exit 0, no xfail/skips.
    Strict Marimo notebooks 06/07, Ruff, CLI --check, guarded replays and artifact
    integrity PASS; E8 counts (30,30,22,7,1,30,23), three E9 hashes unchanged,
    all seven parent flags True. Candidate 2751 bytes unchanged, E1–E7 and
    E7 export/annotation/matched artifacts preserved. See correction section
    of [self-audit](../../.ai-bridge/source-only-agent-status.md#2026-12-19-independent-audit-correction--supersedes-the-prior-offline-implementation-status).
    Nonblocking: resume provenance check follows model loading but precedes
    generation; evaluator caller must pass verified gold. Phase 1.6.7 remains
    OPEN; no official freeze, real execution/evaluation, model load or commit.

12. Independent ChatGPT [re-audit](../../.ai-bridge/source-only-chatgpt-reaudit.md):
    TECHNICAL PASS; prior blocking provenance issue closed. Independently reran
    `pytest -q -rx -p no:cacheprovider .ai-bridge/test_source_only_independent_audit.py tests`:
    367 passed, 8 existing Pandas warnings in 71.80s, exit 0; no skips/xfails.
    Guarded E1–E9 and seven parent flags PASS; 11/11 raw SHA-256 digests match
    prior review (candidate, matched protocol/journal/manifest/four reports,
    annotation CSV, E7 export and historical manifest). Strict Marimo, Ruff,
    standalone CLI --check and exhaustive historical hash audit remain Codex-
    reported. Exact original Molab cell export not byte-verified. Await researcher
    understanding gate and explicit freeze approval; separate approval for
    live execution after verified snapshot, locked runtime and cached model.
    Phase remains OPEN; no scientific source-only results or commit.

13. Source-only understanding gate PASS (19/12/2026, researcher answers in chat).
    Researcher correctly rejected both claims that Source-only below recorded
    Qwen B2 (23/30 = 76.67%) proves BM25 superiority and that source-only errors
    must all be verifier errors. Identified source sufficiency, context-size/content
    confounding, small paired pilot, ambiguity/label disagreement and pipeline
    failures; cited reviewed dev:1016,239,532,1105,1253,1872. Proposed inspecting
    discordant cases, per-label results, uncertainty/paired testing and a possible
    stronger verifier as future diagnostic. Clarifications: single dataset-associated
    source is NOT an upper bound even if sufficient; NEI can be correct under an
    insufficient-evidence scope (dev:1016), so no blanket NEI source unreliability;
    stronger verifier agreement does not prove causal attribution or grounding.
    Below-B2 accuracy alone does not establish insufficiency: review actual paired
    outputs/source/context. Same 30 claims, primary correct/planned, both-valid
    paired view secondary, official labels unchanged; each case = 3.33 pp. Optional
    exact McNemar/interval and per-label analysis are exploratory, not new frozen
    protocol requirements; additional model run is not authorized. This gate is for
    source-only only; no retroactive confirmation of other understanding gates.
    Technical and understanding gates pass; awaiting explicit researcher approval
    to freeze exact candidate SHA-256 2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a.
    No freeze, inference, stage/commit or phase closure authorized by these answers.

14. Researcher explicit freeze approval (19/12/2026): "Tôi phê duyệt freeze
    protocol source_only_dev_pilot_v1 hiện tại, giữ nguyên SHA-256. Chưa phê duyệt
    GPU inference hoặc commit." Candidate direct read: 2751 bytes, SHA-256
    2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a; actual
    diagnostic directory candidate only. Attempted audited freeze CLI with
    HF_DATASETS_CACHE=.venv/matched-audit-datasets and PYTHONPATH=src, but
    CodexPro2 safe command allowlist denied before execution (BLOCKED, not a
    failed protocol verification). No manual file copy or alternate bypass.
    Handoff to local Codex in .ai-bridge/current-plan.md: run approved official
    offline CLI, validate all three hashes, exact protocol bytes and two-file
    directory, record results, stop for independent verification. Freeze is
    authorized but at that point NOT YET EXECUTED/VERIFIED (see item 15). No stage/commit, inference,
    model download/load, snapshot export, result artifacts or phase closure.

15. Official freeze executed by local Codex on 19/12 after explicit item 14
    approval. Audited CLI `--freeze --approve-freeze --protocol-sha256`
    against pinned cached ViWikiFC, exit 0, all three independently reconstructed
    hashes match E9. Directory exactly two files, candidate and official
    [protocol.json](../../experiments/results/error_analysis/source_only_dev_pilot_v1/protocol.json),
    each 2751 bytes and bit-for-bit identical, SHA-256
    `2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a`.
    Source mapping `416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1`,
    task payload `c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3`.
    Post-freeze require_frozen, six matched hashes/manifest, 9 historical raw,
    3 canonical/4 report hashes, annotation and E7 export PASS, Git artifact
    diffs empty. See [freeze self-audit](../../.ai-bridge/source-only-freeze-agent-status.md)
    for exact commands/output. HEAD remains f5b52d1; working tree uncommitted.
    No live results, model loading/download, new inference/retrieval, stage,
    commit or snapshot export. Phase 1.6.7 OPEN; stop for independent freeze
    review and separate researcher decisions.

16. Independent ChatGPT [freeze review](../../.ai-bridge/source-only-freeze-chatgpt-review.md)
    PASS (19/12). Direct directory listing exactly two protocol files; both
    2751 bytes, approved SHA-256 and identical content; 12/12 raw artifact SHA
    comparisons and 6/6 source/test hashes unchanged against prior review.
    Staged diff empty. Independently reran cached candidate/isolation, exclusive
    freeze and execution guard tests: 3 passed, 48 deliberately deselected,
    2 existing warnings in 5.72s, exit 0. Actual freeze CLI exit 0 and exhaustive
    historical raw/canonical audit are Codex-reported, not independently rerun
    (freeze exclusive; no need to repeat). Historical 367-test review pre-freeze;
    candidate-only assertion in pre-freeze replay intentionally not rerun.
    Freeze verified and accepted; no additional code correction required for
    freeze. Next researcher decision: explicit scoped pre-execution commit and
    snapshot authorization (not granted), then Molab runtime/cache preflight and
    separate live-run approval. No stage, commit, model loading/download,
    actual inference/retrieval, snapshot export or scientific results. Phase OPEN.

17. Researcher explicitly approved the 23-file pre-execution commit scope
    on 19/12 (see .ai-bridge/source-only-pre-execution-scope.md). Approval
    includes the narrowly scoped README research-status correction and stage/
    commit only after diff, tests and raw staged blob hash verification. ChatGPT
    corrected README (Phase 1.6.6 technically closed, Phase 1.6.7 still open with
    frozen source-only protocol), directly read all 23 files; the four new
    evidence artifact hashes match their approved pins. Local Codex must review
    exact diff, validate offline, stage exactly the approved paths, verify staged
    blob bytes and report full commit SHA. No snapshot export, push, model load/
    download, GPU/API inference or actual results authorized. Phase remains OPEN.

18. Pre-execution commit BLOCKED (19/12): Codex pre-stage read-only probe
    reports core.autocrlf=true; 7/23 paths would undergo filtering (six code/docs
    plus pinned E7). E7 raw bytes 15306, SHA-256
    e12b3a769d969414b250912e85b88d0a15c56e526a99e5f2535e0e081a6d120d;
    prospective CRLF-to-LF bytes 15170, SHA-256
    71670bc710396f935a6cd198b03a1e4793b8bb2a0254c3d7c8071bd9a4ea1719.
    ChatGPT independently read raw E7 and confirmed approved bytes/hash, no root
    .gitattributes, unchanged working-tree status. Codex self-audit documents
    filter probe; staging and offline verification NOT RUN under stop condition.
    Proposed (NOT AUTHORIZED): add path-specific .gitattributes -text for four
    frozen diagnostic evidence files, accept only verified CRLF-to-LF changes
    on six ordinary source/docs paths, record raw working and staged blob hashes
    separately, expand scope from 23 to 24 files. No global/local autocrlf change,
    no rewrite of artifacts/expected hashes. Await explicit researcher approval;
    no stage/commit/export, inference, model load/download or phase closure.

19. Researcher explicitly approved the scoped byte-preservation mitigation
    (19/12): add root .gitattributes with exactly four diagnostic artifact -text
    entries, expand commit scope to 24 paths, permit only verified CRLF-to-LF
    conversion of the six previously identified ordinary code/documentation
    files. ChatGPT created .gitattributes (318 bytes, SHA-256
    97f37d5894c910c7aad01000405a7d15e8471d332f55f144552d3fe392f6b933);
    raw four evidence hashes still matched before change; no Git configuration
    or frozen artifact change. Local Codex must repeat prospective filter probe,
    run offline verification, compare all approved staged blob bytes/hashes and
    inherited parent hashes, and commit only if all gates PASS. Do not stage
    extra files or accept non-EOL changes; no export, GPU/API inference, model
    loading/download, push or phase closure. Actual stage/commit pending.

20. Molab source-only execution and local verification (23/12/2026): researcher supplied `source_only_dev_pilot_v1-results.zip` after 30 new terminal results and evaluation PASS. Imported execution.jsonl, report.json and manifest.json without byte changes; see [results review](SOURCE_ONLY_RESULTS.md) for raw pins and metrics. Reconstructed exact snapshot SHA-256 from commit 7f58aa8 in memory; 27/27 recorded session source hashes verified. Parent journal archive CRLF issue independently identified: 242 inserted CR bytes, LF restoration matches frozen hash. Local .gitattributes adds four precise -text rules (parent journal and three new artifacts); all four prospective filters preserve bytes. Guarded local replay of actual E1–E12 and saved report PASS, four focused tests PASS (12.73 s, four existing Pandas warnings). No new inference/retrieval, stage/commit/export/push. 12 selected cases; four new draft judgments need researcher confirmation and source-only extensions to earlier cases remain draft. Official gold unchanged. Technical results available; researcher closure pending. No further Molab run for this diagnostic.

21. Researcher closure approval (23/12/2026): confirmed the four new summary-based cases with refinements, requested separate dev:997 disputed-gold sensitivity, explicit evidence-only scope and cautious hypotheses; accepted closure with these conditions. [Final preliminary report](SOURCE_ONLY_RESULTS.md) now includes exact claim/source/B2 context/model explanations for direct audit. No retrospective labels changed. Primary taxonomy of four new illustrations: partial support -> full support 2 (dev:939/200; secondary quantifier mismatch in dev:200), insufficient evidence -> contradiction 1 (dev:854, possible background knowledge outside the evidence-only standard, not proven), disputed gold 1 (dev:997). Excluding dev:997 only, n=29: B2 22/29, Source-only 21/29; macro-F1 0.747371/0.708156 respectively; paired both/source-only/B2/neither 19/2/3/5; exact McNemar p=1.0. All-30 frozen scores and official labels unchanged. `pytest -q -p no:cacheprovider .ai-bridge/test_phase167_results_replay.py` exit 0, 4 passed in 18.84 s, four existing Pandas4Warning; actual artifact/complete notebook replay and sensitivity assertions verified. Full suite not rerun for docs-only edits. Technical + researcher closure accepted; Git commit/export by researcher still pending. Prior exact Molab notebook source missing; functional replay only. No need for more Molab execution in Phase 1.6.7. No stage, commit, push, new inference or export by ChatGPT.

Các checkpoint gốc (Lesson 5 ngày 18/12 và bốn snapshots ngày 10–13/12) được giữ
nguyên tại repo root nếu còn trong workspace. Chúng là history, có trạng thái
Git và phase cũ. Current context dùng file này; khi cần nội dung không còn trong
checkpoint, đọc snapshot gốc và xác minh lại evidence. Không suy diễn deadline,
quota, model ranking hoặc publication guarantee.
