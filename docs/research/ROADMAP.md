# Research roadmap

Status is based on the supplied checkpoints, Git history at e5d02a7 and local
artifacts. Technical closure of earlier milestones was recorded in the checkpoints;
learning understanding and research validity are separate. Current handoff is
[CONTEXT_CHECKPOINT](CONTEXT_CHECKPOINT.md).

## Phase 1 — Foundation and first implementation

| Phase | Objective and scope | Deliverable / acceptance criterion | Dependency | Current status |
|---|---|---|---|---|
| 1.1 | LLM foundation | Explain model, tokens, generation and sampling | None | Learned, closure reported; quiz score unverified |
| 1.2 | Information retrieval | Explain BM25, ranking and retrieval metrics | 1.1 | Learned, closure reported |
| 1.3 | RAG foundation | Explain retrieval, grounding and verification | 1.1–1.2 | Learned, closure reported |
| 1.4 (A/B) | Local/Molab setup and dual LLM | Environment, source import, shared clients and smoke evidence | 1.1 | Technically closed, c84c468; later integration artifacts at 301fe40 |
| 1.5 | Dataset EDA, leakage, evidence and hop analysis | Pinned dataset, EDA report, B0, draft annotation and corpus candidate | 1.4 | Technically closed, 1fd977b; human annotation review pending |
| 1.6.1 | Dataset loader and evaluation records | Stable IDs, split/inference/gold separation and fingerprints | 1.5 | Closed, f8c8d90 |
| 1.6.2 | BM25 retrieval | Deterministic retriever and Windows/Molab comparison | 1.6.1 | Closed, 6e8660f |
| 1.6.3 | B1 Direct LLM | Shared direct prompt, historical dev pilot and new-config smoke | 1.6.1, 1.4 | Closed, 1ce963f and 301fe40 |
| 1.6.4 | B2 evidence-grounded, one-pass RAG | Theory, prompt/context, integration, pilot, refactor and reproducibility | 1.6.2–3 | Closed, e1234dd |
| 1.6.5.2 | Classification | Shared failure-aware metrics and historical reproduction | 1.6.3–4 | Closed, f433f13 |
| 1.6.5.3 | Retrieval/citation | Source hit/MRR, citation validation, diagnostics and historical reproduction | 1.6.5.2 | Closed, 44e98f3 |
| 1.6.5.4 | Resources/reliability | Missing-aware accounting, failure and latency metrics | 1.6.5.2 | Closed, 69dc025 |
| 1.6.5.5 | Unified reporting | Validated canonical reusable reports | 1.6.5.2–4 | Closed, ef43e67 |
| 1.6.5.6 | Offline reproduction | Frozen four reports and manifest, hashes and equivalence flags | 1.6.5.5 | Closed, 3bf043c |
| 1.6.6 | Matched baseline comparison | Frozen protocol; 60 Qwen + 60 Gemini terminal tasks; paired evaluation and audited artifacts; human approval | 1.6.5.6 | Technically closed, researcher commit f5b52d1; 120 terminal tasks, four reports reproduced, manifest frozen and independent technical review accepted; scientific/understanding gates separate |
| 1.6.7 | Preliminary error analysis | Error taxonomy and annotated illustrative cases, NEI scope/source sufficiency/source-only analysis, implications for method | 1.6.6 | Researcher-approved closed (23/12/2026); closure commit pending. 8 prior E7 cases human-reviewed; four new illustrations confirmed with refinements based on summaries (exact evidence in appendix); previous source-only extensions remain analyst observations. Frozen 30/30 actual Molab results, offline replay PASS (4 focused tests), Source-only 21/30 vs B2 23/30; exploratory dev:997-excluded 21/29 vs 22/29. Official gold unchanged; evidence-only prompt versus dataset annotation scope and causal/benchmark limits documented. No further Molab execution needed. [Results](SOURCE_ONLY_RESULTS.md). |

Earlier checkpoints also record 1.7 as a foundation review (diagrams,
pseudocode, defense questions, checkpoint). Its independent status and placement
are pending researcher confirmation; error analysis remains 1.6.7. No new phase
is created here. Phase 1.6.5 is the parent evaluation milestone; a separate
1.6.5.1 implementation closure was not documented in the latest checkpoint.

The earlier Phase 1.5 lesson sequence was 1.5.1 dataset fundamentals, 1.5.2
loading, 1.5.3 EDA, 1.5.4 evidence/corpus/leakage, 1.5.5 dependency analysis
and 1.5.6 evaluation protocol/dataset report. The draft annotation validation
and formal protocol remain open as indicated above.

## Phases 2–5 — Planned research

23 Dec: [Exploratory results and design notes](ITERATIVE_PILOT.md). Phase 2
literature mapping and Phase 3 offline prototype started in parallel. Approval,
dataset suitability and live validation remain open.

| Phase | Objective and scope | Expected deliverables and acceptance criteria | Dependencies | Status |
|---|---|---|---|---|
| 2 Research Design & Literature Review | Literature (HALT, FIRE, AFEV, ProgramFC and related work); RQs and novelty/gap; dataset suitability and formal protocol | Source-backed literature matrix, research proposal, justified method/hypotheses, evidence suitability, approved experiment design; human review | 1.6 findings; literature may begin alongside baselines if approved | Pending |
| 3 D-CCAR Implementation | B3 fixed iterative → decomposition/alignment → coverage/adaptation/stopping → B4 CCAR → dependency DAG/bridge resolution/query rewrite → M1 | Tested modular methods, validated state/logic and traceable evidence, shared components and instrumentation, approval of proposed method | Phase 2 design | Pending |
| 4 Formal Benchmark & Evaluation | Freeze configurations, datasets, budgets, prompts, failure policy and source; dev tuning, test final; evaluate methods and ablations | Raw artifacts, reproducible reports, paired/within-backbone comparisons, resources, uncertainty, error/claim-type analysis, scientific review | Phase 3, approved design and resource budget | Pending |
| 5 Research Paper | Research narrative, report/paper, reproducibility and defense | Evidence-backed manuscript (methods, related work, results, ablations, limitations), figures/tables, reproducibility package, slides and defense review | Phase 4 results | Pending |

B0 majority class is an official-test reference already measured. B1/B2 are
implemented; B3 retrieval and the B4/M1 control prototype have offline tests only. Earlier proposal
has five LLM/RAG methods × two backbones (10 combinations, plus B0, ablations,
tracks/repeats where justified). Sample size, budget, dataset tracks, early
stopping ablation and formal protocol are pending. Follow [DECISIONS](DECISIONS.md)
for constraints; dates and publication target remain unconfirmed.
