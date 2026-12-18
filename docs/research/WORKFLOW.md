# Research and collaboration workflow

The human researcher owns methodology, learning validation, authorization and
final approval. The repository holds canonical shared context. ChatGPT Web
handles theory, research supervision, critical reasoning, methodology,
experimental design and independent audit. Codex IDE implements, refactors,
tests and documents approved work. CodexPro2 connects ChatGPT to the local repo;
confirm active path and workspace each session. Molab runs interactive learning
and explicitly authorized GPU/API experiments.

## Learning-first sequence

1. ChatGPT explains the theoretical foundation, concrete examples and assumptions.
2. ChatGPT prepares learning cells.
3. Researcher runs the cells on Molab.
4. Researcher provides execution outputs and relevant cell source/export.
5. ChatGPT verifies outputs and discusses understanding with the researcher.
6. Synchronize executed learning cells into the local notebook through CodexPro2
   or an exported notebook. Verify relevant paths and cell identity.
7. Codex refactors the synchronized implementation, retaining educational intent,
   useful names/outputs and validated behavior/configuration.
8. Codex writes appropriate tests and runs technical/static checks.
9. Codex prepares a self-audit with evidence and limitations.
10. ChatGPT independently audits implementation and available evidence.
11. Researcher approves and commits the milestone.
12. Update research documentation at meaningful milestones.

Use the full sequence for learning notebooks and research implementation;
routine documentation or targeted maintenance may use the applicable steps.
Explain in Vietnamese, with concrete examples, pseudocode and critical questions.
Understanding requires the researcher's own answers; runtime PASS cannot establish it.

## Recover context

At session start inspect Git status and recent commits; read [AGENTS](../../AGENTS.md),
[checkpoint](CONTEXT_CHECKPOINT.md), relevant [roadmap](ROADMAP.md) and
[decisions](DECISIONS.md) entries, then relevant code/artifacts. Report material
conflicts before editing. Conversation history and older checkpoint snapshots add
context; use repository evidence to resolve implementation status. Keep prior
learning/decision context where it remains relevant. Human researcher resolves
methodology conflicts. Do not invent status or infer successful execution from
a committed implementation.

## Synchronize and execute safely

- Use the current local repository and correct CodexPro2 workspace rather than
  stale snapshots. Verify imported module paths and source provenance; use a
  fresh kernel when source changes. See [source snapshot procedure](../experiment_versions.md#source-snapshot-workflow-for-future-runs)
  for Git archive and manifest.
- Before refactoring, check executed cells are present. Preserve earlier cells
  and meaningful outputs, prevent duplicate definitions, respect Marimo
  dependencies, and keep inference behind explicit controls. If exact cell
  source is unavailable, report the limit and distinguish functional
  equivalence from byte equality. Do not silently invent executed code.
- Preserve frozen data, prompts, config, artifact bytes and ordered samples.
  Gold labels, PairID and gold IDs remain evaluation-only. Never fabricate
  evidence or results; preserve failure statuses and true missing measurements.
  Record source, package/GPU environment, model/version, timings, tokens,
  retrieval results and error fields as observable. Do not silently alter
  experiment methodology.
- Upload approved snapshots without credentials, weights, .venv or caches.
  Keep the snapshot manifest, original Molab outputs and provenance together.
  Preserve journals across resumes; unmatched started tasks require manual
  investigation. API/GPU inference and weight downloads require explicit
  authorization. See [matched execution instructions](../../README.md#run-the-matched-qwen-pilot-on-molab).
- A tool restriction is a limitation of that audit environment; report the
  blocked command and use the appropriate authorized local verification.
  Do not claim a restricted independent check passed.

## Audit and phase closure

For each milestone, include changed files, implementation summary, acceptance
criteria, exact commands, counts/exit codes, artifact integrity where relevant,
known limitations, unverified requirements and remaining actions. Use these
labels consistently:

| Status | Meaning |
|---|---|
| PASS | Executed check succeeded or directly verified evidence establishes the stated criterion |
| FAIL | Executed check or evidence contradicts the criterion |
| NOT RUN | Check not executed |
| BLOCKED | Required check could not be executed; state the reason |
| NOT APPLICABLE | Criterion does not apply |

Passing unit tests alone is insufficient to close a research phase. Separate
source review, offline reproduction, live inference and independent audit;
validate the required experimental deliverables and acceptance criteria in the
roadmap. The researcher approves staging/commit/closure. Review the exact diff,
stage explicit approved files and preserve other local files. No autonomous
phase closure. Update the checkpoint and decisions after meaningful changes;
record full Git SHA, dirty state, evidence date, protocol fingerprints and
unresolved issues. Keep roadmap/decision history separate from handoff details.

## Recommended model allocation (configurable)

| Task | Suggested model or reasoning effort |
|---|---|
| Routine explanations, straightforward tasks | GPT-6.2 Sol Instant |
| Technical planning, learning cells, implementation audits | Medium |
| Error analysis, research design, literature and scientific reasoning | High |
| Difficult methodology and novelty review | Extra High |
| Critical scientific review gates | Astra Pro when available |
| Repository implementation, refactoring, testing | Codex |

Suggested Astra gates: end Phase 2 (proposal/design), end Phase 4 (scientific
validity), end Phase 5 (manuscript/reviewer simulation). Availability may vary;
these preferences are workflow recommendations with no application dependency.
Verify sources, code and artifacts independently of model choice.
