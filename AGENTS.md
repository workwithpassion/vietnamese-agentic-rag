# Repository instructions

This student research repository studies Vietnamese fact verification with a
proposed D-CCAR method. Preserve the learning-first collaboration between ChatGPT
Web, Codex IDE, CodexPro2, Molab and the human researcher.

## Start each session

- Inspect Git status and recent commits. Read
  [current context](docs/research/CONTEXT_CHECKPOINT.md),
  relevant [roadmap](docs/research/ROADMAP.md) and [decisions](docs/research/DECISIONS.md),
  then [workflow](docs/research/WORKFLOW.md) and relevant source/artifacts.
- Report material conflicts before proceeding. Current repository evidence
  establishes implementation status; human researcher owns research decisions.
- Respect the assigned scope and existing work. Keep code simple and reusable.
  Avoid extra frameworks, abstractions and speculative optimization.

## Research boundaries

- No real API/GPU inference or model downloads without explicit authorization.
  Never expose credentials or silently alter model/prompt/data/experiment methodology.
- Preserve frozen protocols and historical artifacts. Do not add gold labels,
  PairID or gold source IDs to inference; retain observed results, failure statuses
  and missing measurements. A failure is never NEI; missing values remain null.
- Scientific novelty, causality and benchmark conclusions require actual evidence.
- Before notebook refactors verify executed learning cells have been synchronized;
  preserve educational intent, validated behavior, meaningful names/outputs and
  Marimo dependencies. Avoid duplicates and state byte-equivalence limitations
  if original executed cells are missing.

## Verification and closure

- Run relevant tests, strict Marimo checks and offline replay/artifact integrity
  checks when applicable. Use fake clients for tests.
- Self-audit with exact commands, statuses, results, limitations and remaining
  actions. Record evidence in the checkpoint at meaningful milestones.
- Unit tests alone do not close research phases. Independent ChatGPT audit and
  researcher approval precede milestone closure and commit. Stage only approved
  files when authorized, preserve unrelated work and untracked archives.
