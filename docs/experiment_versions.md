# Experiment versions and reproducibility

This note records the version changes and environment differences identified after
Phase 1.6.1. It distinguishes the current Windows lockfile from versions observed in
the saved Molab runs.

## Changes to the notebooks

- `00_llm_inference.py` loads both the Qwen tokenizer and model from revision
  `b968826d9c46dd6066d109eabc6255188de91218`, the same pin used by the shared client.
  The verified model is `Qwen/Qwen3-8B`. See Phase 1.6.3 below for the current
  generation settings and BF16 requirement.
- `00_shared_integration_check.py` accepts an uploaded repository path and a
  snapshot SHA. Select a provider and press the run button to start inference.
  Downloads include a UTC timestamp. The notebook declares the common and
  Gemini dependencies. Qwen uses the GPU packages available in the prepared
  CUDA runtime. `rank-bm25` and GPU-specific packages were removed from its
  inline metadata.
- `pyproject.toml`, `uv.lock`, the Python pin and historical JSON results are
  unchanged. The saved Molab environment report still has
  `source.import_test.status = "not_run"`. The historical shared Gemini and Qwen
  reports each show 3/3 correct and 3/3 valid JSON cases, with unknown source Git SHA.

## Versions observed

| Component | Local Windows | Molab evidence |
| --- | --- | --- |
| Python | 3.13.11 | 3.13.11 |
| Marimo | 0.26.1 | 0.26.1 |
| Gemini SDK | 2.31.0 | 2.31.0 in Gemini and shared integration reports |
| datasets | 5.2.0 | 5.1.0 |
| pandas | 3.1.2 | 3.0.6 |
| Pydantic | 2.14.4 | 2.14.1 |
| scikit-learn | 1.10.0 | 1.9.1 |
| NumPy | 2.5.5 | 2.5.5 in the setup report, 2.4.6 in Phase 1.5 |
| Qwen GPU stack | Optional Linux dependencies, absent from default Windows setup | Standalone reports Torch `2.11.0+cu130` and Hub `2.2.0`. Shared Qwen reports Torch `2.11.0` and Hub `2.7.0`. |

The Phase 1.5 notebook pins the observed datasets, pandas and scikit-learn
versions. Opening it in the default local `.venv` uses that environment's
versions instead. Both dataset notebooks use ViWikiFC revision
`0089cbaac1a58458893b11c5cc067c4a37843f8c`. The Phase 1.6.1 refactor was
verified on the pinned dataset locally.

## Checklist for new experiments

1. Choose one runtime for a set of comparable baseline runs. Keep the official
   split, dataset revision, ordered record IDs, seed where applicable, and
   evaluation procedure consistent across those runs.
2. Export a clean source snapshot. Record its full Git SHA and run the Molab
   environment notebook's source import test against the extracted root.
   Save a new dated environment report. A SHA entered for an uploaded snapshot
   is recorded as manual and unverified.
3. With each run, save actual dependency versions, model and revision or
   provider-reported model version, and generation settings. Link the run
   to its environment report. The shared smoke test records source, package
   versions and model settings. Its three fixed prompts do not use ViWikiFC,
   so record dataset provenance separately for dataset-based experiments.
4. Use claim-only prompts for Direct LLM. Keep PairID, gold verdict and source
   document ID out of model inputs. If recreating the pilot, compare all 30
   sample-to-record pairs against the historical mapping.

## Run the reproducibility preflight

Run the check in the same environment that will run the baseline. It uses the
shared dataset preparation functions with the pinned ViWikiFC revision and
checks the expected row counts and evidence availability. It can fetch the
dataset if it is absent from the cache. It records installed package versions
and probes CUDA/BF16 through PyTorch if installed.
It also checks the revision recorded in the loaded Arrow cache paths for train,
dev and test. If the loader falls back to another revision, or a cache layout
does not expose a common revision, review the failed check before using the data.

From the repository root on Windows, use the existing `.venv`:

```powershell
uv run --no-sync python scripts/check_reproducibility.py
```

On Molab, upload the source snapshot and run it with the active runtime's Python:

```bash
python /path/to/vietnamese-agentic-rag/scripts/check_reproducibility.py
```

For a snapshot without Git metadata, add `--source-sha <full-commit-sha>` using
the SHA collected before upload. The report marks the value as manual and
unverified. For a Git checkout, the script records HEAD and the dirty status.
A dirty checkout may include changes outside that commit.

Each run saves a new JSON file under `experiments/results/setup/` with a UTC
timestamp in its name. Use `--output <new-file.json>` to choose another location.
The script refuses existing paths. A mismatch in the expected counts still
produces a report and returns exit code 1.

## Compare two reports

1. Check that both reports passed all counts and used the same dataset revision
   and fingerprint format. Confirm the source SHAs and check whether either
   checkout was dirty or stamped with an unverified SHA.
2. Compare all four SHA256 values under `fingerprints`. They cover ordered
   retrieval documents, dev inference inputs, dev gold records, and the official
   test manifest. The format hashes UTF-8 JSON containing an ordered column list
   and ordered rows. It preserves text exactly and represents missing values
   as JSON `null`. It does not include the pandas index.
3. If a hash differs, pause the baseline comparison. Check the source snapshot
   and dataset revision first. Then inspect the affected table for changes in
   record order, text, labels, or source document mappings. Matching counts
   alone cannot resolve those differences.
4. If all hashes match but package or GPU versions differ, record the differences.
   Equal hashes confirm the four prepared tables match. For model comparisons,
   use the same chosen runtime and verify the model revision and settings
   separately before combining results.

## Compare Phase 1.6.2 BM25 runs

Open `notebooks/03_naive_rag.py` in the prepared local or Molab runtime. On
Molab, upload the repository structure with `src/`, `scripts/` and the notebook.
Set `VIWIKIFC_REPO_ROOT` to the extracted root if the notebook runs elsewhere.
For a snapshot without Git metadata, optionally set `VIWIKIFC_SOURCE_SHA` to
its full commit SHA. A manually supplied SHA is marked as unverified.

Click **Run BM25 on official dev** and download the dated JSON report and JSONL
predictions together. Keep each pair in the same directory. The notebook
checks the four validated dataset fingerprints before indexing the 3,812 train
documents. Token hashes use ordered document or record IDs with each exact
token sequence encoded as compact JSON array text. K=5 remains provisional
for B2.

```powershell
uv run --no-sync python scripts/compare_bm25_runs.py path/to/windows_report.json path/to/molab_report.json
```

The comparator requires identical dataset and token fingerprints and exact
agreement on query order and ranked document IDs. Full precision exported
scores must satisfy `abs(candidate - reference) <= 1e-9 + 1e-9 * abs(reference)`.
Hit counts and denominators must match exactly. Floating metrics use absolute
tolerance `1e-12`. Build and retrieval times are excluded from comparison.
Investigate the reported record ID if rankings differ, including near ties.
Do not reorder or round scores to make the rankings match.

Source Evidence Hit@K scores the one mapped source when present. `all_dev`
keeps the two records without source mappings in its denominator as misses.
The available-source scopes exclude those records. This protocol does not
measure recall over all potentially relevant evidence.

### Recorded Windows and Molab comparison

- **Source commit** `f79e9a96aaa08bd0dbc6634d3f7588a934bf7bca`. The Windows
  report records the SHA from Git with `dirty: false`. The Molab report records
  the same SHA as `manual (unverified)`, with no dirty status.
- **Source archive** `vietnamese-agentic-rag-f79e9a9.zip`. The local ZIP has
  SHA256 `7c8cc4d99897961f6cbd3cf1e96d3ecae0447c5627248a4530d47012cd0e164f`.
  Its ZIP comment records the full commit SHA. All 16 archived files match
  their commit contents after normalizing CRLF line endings to LF. This
  verifies the local archive. The Molab run did not independently record an
  archive checksum.

| Role | Report used |
| --- | --- |
| Windows reference | [`bm25_dev_baseline_20261213T024731144518Z.json`](../experiments/results/retrieval/windows/bm25_dev_baseline_20261213T024731144518Z.json) |
| Molab candidate | [`bm25_dev_baseline_idontknowwheretofindtimestamp.json`](../experiments/results/retrieval/molab/bm25_dev_baseline_idontknowwheretofindtimestamp.json) |

The Molab report's recorded timestamp is `2026-12-13T03:00:47.171239+00:00`.
The comparator read each report's sibling JSONL using its `predictions_file`
field. It exited with code 0 and returned the following output.

```text
MATCH: dataset/token fingerprints, 2090 ordered rankings, 20900 scores, and metrics
```

Package differences below come from the two BM25 reports. An em dash means the
report records `null` for that package.

| Package | Windows | Molab |
| --- | --- | --- |
| datasets | 5.2.0 | 5.1.0 |
| pandas | 3.1.2 | 3.0.6 |
| huggingface-hub | 2.7.0 | 2.2.0 |
| scikit-learn | — | 1.9.1 |
| pydantic | — | 2.14.1 |
| google-genai | — | 2.31.0 |
| torch | — | 2.11.0 |
| transformers | — | 5.20.1 |
| safetensors | — | 0.8.0 |

Python `3.13.11`, NumPy `2.5.5`, rank-bm25 `0.2.2`, and Marimo `0.26.1`
match. Both reports record `null` for Accelerate. The comparison establishes
agreement for the measured BM25 outputs within the tolerances above.

## Phase 1.6.3 B1 direct verification and backbone configuration

B1 evaluates a claim without retrieval or external evidence. The shared
`DirectVerificationResult` has `verdict` and `explanation`. Evidence-based
verification continues to validate evidence IDs through `VerificationResult`.
The frozen pilot uses official dev at ViWikiFC revision
`0089cbaac1a58458893b11c5cc067c4a37843f8c`. It selects 10 claims per gold label
using the existing stratified SHA256 sampling with seed 42. The request only
contains the claim and the versioned prompt.

| Frozen artifact | Value |
| --- | --- |
| Pilot SHA256 | `b597bd8e864056d61081aa94b43cbb72441d7a829dc2cb0e62c9db3436635586` |
| Prompt version | `b1_zero_shot_v1` |
| Prompt SHA256 | `6a5765d4a6b327f31c560d2ff0d1a35d93395e59aabc816030e97248d51cf933` |

| Backbone | Historical pilot | Current development |
| --- | --- | --- |
| Gemini `gemini-3.5-flash-lite` | Sent `temperature=1.0`. No local top-p, top-k or seed. | Omits temperature, top-p and top-k. Sampling is managed by the provider. |
| Qwen `Qwen/Qwen3-8B` | `max_new_tokens=256` | `max_new_tokens=512` |

Gemini keeps thinking `minimal`, an output limit of 1024, native JSON Schema,
grounding disabled, timeout 60000 ms, one attempt, and `google-genai==2.31.0`
on the same Gemini Developer API endpoint. Google documents that the three
retired sampling parameters are ignored for this model.
[Official Gemini API changes](https://aistudio.google.com/docs/whats-new-gemini-3.6#api-changes-and-parameter-updates)

Qwen keeps revision `b968826d9c46dd6066d109eabc6255188de91218`, BF16 on
`cuda:0`, thinking disabled, seed 42, sampling enabled, temperature 0.7,
top-p 0.8, top-k 20 and min-p 0.0. The longer limit gives future structured
tasks more room. It has no demonstrated accuracy benefit. The reported
historical failure at `dev:532` was an unescaped quotation mark rather than
token truncation. Outputs are still validated without automatic repair,
constrained decoding or retries. [Official Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B)

The shared client configuration classes define the development defaults.
The standalone smoke notebooks also read those defaults from the repo source.
The Qwen smoke notebook requires BF16, matching the shared client and the
historical pilot runtime. Future equivalent verification calls should use the
same configuration for B1 → B2 → B3 → B4 → M1 within each backbone. Gemini
and Qwen are independent experimental backbones. Define any task-specific
generation limits before formal evaluation. Record the dataset, prompt, model,
runtime, split, and handling of missing or failed predictions with every run.

The restored prompt payload matches both recovered historical reports. For
Gemini, the recovered initial report and predictions were joined with the
resume report after checking the pilot IDs and fingerprints, the prompt hash,
and the complete historical model configuration. The
[offline consolidation](../experiments/results/b1/gemini/b1_gemini_consolidated_historical.json)
retains all 31 attempts across two sessions, including HTTP 429 at `dev:1715`.
Selecting the first valid prediction per record yields 30 predictions and
18 correct against the regenerated pinned pilot gold. Preliminary pilot
accuracy is 0.60 and macro-F1 is 0.5786561264822135. The historical Qwen run
retains all 30 attempts, including invalid JSON at `dev:532`. Rescoring
verified 29 valid and 13 correct predictions.

These are preliminary pipeline checks. Historical source SHA remains unknown
and the recovered Gemini resume report carries forward its initial
environment metadata. Development settings do not enter either historical
score. The recovered files and their checksums are listed in
[RECOVERY_NOTES.md](../RECOVERY_NOTES.md).

The updated notebook has separate explicit buttons for the B1 pilot and the
Gemini continuation. Opening it prepares and verifies the data without calling
either model. Each new initial or resume session captures its own source and
runtime metadata. Further resume clicks in the same kernel skip records with
a valid verdict in any previous session of that pilot run. Download each
session's report before resetting the kernel. The new settings were checked offline
against request construction and do not yet have live pilot measurements.

## Phase 1.6.4.4 B2 development pilot and Phase 1.6.4.5 refactor

B2 used the frozen balanced pilot of 30 official dev claims, with 10 per gold
label. The ViWikiFC revision, sampling seed 42, and pilot SHA256 are the same
as the B1 pilot above. BM25Okapi indexed 3,812 train-only documents with
`k1=1.5`, `b=0.75`, and `epsilon=0.25`. It kept positive scores, broke ties
by ascending document ID, and supplied up to five evidence documents per
claim. Each attempt used one retrieval call and one generation call, including
when the evidence list was empty. The request contained the claim and ordered
`document_id` and `text` fields. The shared `VerificationResult` schema checked
the verdict and citation IDs. The pilot used prompt `b2_evidence_grounded_v1`
with SHA256 `3690fbba6230efd79aa98d1371ca96f638c3c0c138974b43f21b35f8b1b24330`.

Gemini used `gemini-3.5-flash-lite` with minimal thinking, a 1024-token output
limit, disabled grounding, native JSON Schema, and a 60000 ms timeout.
Qwen used `Qwen/Qwen3-8B` at revision
`b968826d9c46dd6066d109eabc6255188de91218` on CUDA with BF16 and thinking
disabled. Qwen sampled with seed 42, temperature 0.7, top-p 0.8, top-k 20,
min-p 0.0, and a 512-token output limit. The historical B1 configurations
differ from B2. B1 Gemini sent `temperature=1.0`, while B2 Gemini used
provider-managed sampling. The B1 Qwen output limit was 256 tokens.

| Backbone | Valid predictions / attempts | First-attempt accuracy | Final accuracy | Final macro-F1 | Source evidence Hit@5 | Citation validity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini | 30 / 32 | 21/30 (0.7) | 22/30 (0.7333333333333333) | 0.7111111111111111 | 29/30 | 30/30 |
| Qwen | 30 / 30 | 23/30 (0.7666666666666667) | 23/30 (0.7666666666666667) | 0.7576913297737096 | 29/30 | 30/30 |

Gemini stopped at HTTP 503 on `dev:537` in the initial session and on
`dev:1016` in the first manual resume. A second manual resume finished the
pilot. The checkpoint retains both failures and all 32 attempts. First-attempt
accuracy uses the first attempt for each of the 30 claims, with failures
counted as incorrect. Final accuracy selects each claim's first valid
prediction across sessions. Qwen completed its pilot in one session.

| Frozen artifact | Canonical SHA256 |
| --- | --- |
| [Gemini checkpoint](../experiments/results/b2/b2_gemini_checkpoint_complete.json) | `f788a41dfe481feeff6be4a09230ecf3222ce793deecbfe46b6aa8cce2251268` |
| [Qwen checkpoint](../experiments/results/b2/b2_qwen_checkpoint_complete.json) | `86ee450d763d40b3fd1fc21801346be5897687f1ae5419df95d7c90ea0166a9e` |
| [Combined evaluation](../experiments/results/b2/b2_dev_pilot_evaluation_20261213T130312839572Z.json) | `0331f7bba34e521ffc6961d73d0f3d8fe8ea30b27170a260ebe28e509c268159` |

Canonical hashes use UTF-8 JSON with sorted keys, compact separators,
unescaped Unicode, and preserved array order. The combined evaluation
records both checkpoint hashes. All original Molab sessions report an
unknown runtime Git SHA. These are preliminary pilot results. Source hits
measure recovery of the dataset's source document. Citation validity measures
compliance with the allowed evidence IDs. Semantic sufficiency was outside
the pilot audit.

The refactor moved prompt construction and B2 verification into
[`src/verification/naive_rag.py`](../src/verification/naive_rag.py) after
pilot execution. Section 5 of the [local B2 notebook](../notebooks/03_naive_rag.py)
recomputes classification, retrieval, resource, and reliability results from
the frozen checkpoints and pinned pilot gold. Click **Evaluate frozen B2
checkpoints** using an environment with the pinned dataset already cached
for offline evaluation. The notebook verifies checkpoint identities and
compares the recomputed report with the frozen Molab evaluation. Counts and
record-level fields are compared directly. Float comparisons allow relative
and absolute tolerances of `1e-12`. The download uses a new
`b2_dev_pilot_reproduced_*.json` filename. This evaluation performs zero new
model calls.

## Phase 1.6.5.2 shared classification evaluation

[`select_first_valid(attempts)`](../src/evaluation/classification_metrics.py)
requires nonblank string record IDs and a globally unique, positive integer
`attempt_index` that encodes chronological order. It preserves the input
history and returns the first valid attempt for each record, or the first
failure when all attempts for that record fail. Selection uses attempt data
alone. A normalized row with status `ok` must have a label in the fixed
`SUPPORTED`, `REFUTED`, `NEI` order. Other nonblank statuses count as failures.
The caller validates method-specific structured output before normalizing it.
The learning notebook checks historical parsed-verdict consistency at this
boundary. Semantic correctness and citation validity require separate checks.

[`evaluate_classification(gold, selected)`](../src/evaluation/classification_metrics.py)
uses gold as the planned workload and preserves its order in a validated,
one-to-one left join. It rejects duplicate, invalid, or unexpected IDs,
invalid gold labels, and inconsistent successful predictions. The aligned
`attempted`, `valid`, and `correct` flags distinguish missing attempts,
unresolved attempts, incorrect predictions, and correct predictions. Failed
attempts stay unresolved unless selection finds a valid attempt. An `ok`
prediction with label `NEI` is scored as a regular class.

Valid-only accuracy, macro-F1, and per-class precision, recall, F1, and
support use only valid predictions. Macro-F1 includes all three labels, and
undefined class metrics use zero when at least one prediction is valid. With
no valid predictions, accuracy, macro-F1, and per-class rates are `None`.
Supports and the fixed 3×3 confusion matrix are zero. Correct over planned
divides correct predictions by all gold rows, including any unresolved or
missing attempts. Empty gold and empty predictions give zero counts and
`None` for correct over planned.

The [learning notebook](../notebooks/06_evaluation.py) retained its 12
synchronized cells and reproduced all four pilots from cached gold at
revision `0089cbaac1a58458893b11c5cc067c4a37843f8c`. It checked the imported
module paths, artifact identities, dataset fingerprints, and the regenerated
ordered pilot IDs and fingerprint.

| Experiment | Attempt rows | Valid | Correct | Valid-only accuracy | Valid-only macro-F1 | Correct over planned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 Gemini | 31 | 30 | 18 | 0.6 | 0.5786561264822135 | 18/30 |
| B1 Qwen | 30 | 29 | 13 | 0.4482758620689655 | 0.4440422322775264 | 13/30 |
| B2 Gemini | 32 | 30 | 22 | 0.7333333333333333 | 0.7111111111111111 | 22/30 |
| B2 Qwen | 30 | 30 | 23 | 0.7666666666666667 | 0.7576913297737096 | 23/30 |

Each pilot planned and attempted 30 unique records. B1 Qwen had one
unresolved record. The offline replay matched counts, label order, and
confusion matrices exactly. It matched the stored aggregate scores and the
published B2 per-class rates at relative and absolute tolerance `1e-12`.
All five published B1 recovery hashes matched the checkout bytes, all three
B2 canonical hashes matched, and the tracked historical results matched
`e1234dd`. The replay made zero model calls. Differences between these pilots
reflect historical configurations and cannot isolate the effect of retrieval.

| Verification command | Result | Exit code |
| --- | --- | ---: |
| `python -m pytest -q tests/test_classification_metrics.py` | 27 passed | 0 |
| `python -m pytest -q --tb=short` | 157 passed, including the previous 130 tests | 0 |
| `python -m marimo check --strict notebooks/06_evaluation.py` | Static check passed | 0 |
| `git diff --exit-code e1234dd -- experiments/results` | Tracked results match the phase baseline | 0 |

To replay the historical cells headlessly, run the following from the
repository root in the project environment with `HF_HUB_OFFLINE=1`,
`HF_DATASETS_OFFLINE=1`, and the pinned dataset available in the local
Hugging Face cache. This run passed with exit code 0.

```python
import runpy

_, definitions = runpy.run_path("notebooks/06_evaluation.py")["app"].run()
assert definitions["classification_equivalence_passed"]
```

## Phase 1.6.5.3 shared retrieval evaluation

The [legacy BM25 evaluator](../src/evaluation/retrieval_metrics.py) retains
complete record coverage, the six dev scopes, Hit@1/3/5/10, and MRR@10
with the original output fields. The new
`evaluate_retrieval_observations(gold_records, observations, *, retrieval_depth, cutoffs)`
uses the recorded requested depth. Cutoffs must be distinct positive integers
within that depth, and returned lists may be shorter. The evaluator validates
record IDs, gold labels, and ordered, unique retrieved document IDs. An empty
retrieved list is an observation. A missing observation row retains the
planned record with an unknown hit outcome.

Hit@K divides the number of sources found at rank K or earlier by the
observed records in the scope. MRR@K averages the reciprocal of the source
rank, with a zero contribution for observations without a hit by K.
All-record scopes include observed records whose gold source is unavailable.
Available-source scopes require a known source and can also restrict the
gold verdict. Mean returned documents uses the same observed denominator.
Each scope reports planned, observed, and unobserved counts. A scope with no
observations has zero hits and undefined rates. These functions score a
single recorded ranking per record.

[`evaluate_citations(gold_records, selected)`](../src/evaluation/citation_metrics.py)
audits the selected verdict and citation IDs with `VerificationResult` and
`validate_evidence_ids()`. Failed or absent predictions stay unassessed.
Malformed structured output is recorded separately from a failed ID contract.
Citation-valid rate divides the number of contract-valid predictions by
schema-valid candidates that reached the contract check. Valid NEI with
empty citations stays in this denominator. `total_cited_ids` counts raw
entries among checked candidates. Mean cited documents counts distinct IDs
per contract-valid candidate, including valid NEI. Source citation hit rate
uses contract-valid SUPPORTED and REFUTED predictions with a known source.
Rates and means with an empty denominator are `None`. The pilot's 100%
citation-valid rate applies to the selected valid predictions. Citation ID
matches measure the ID contract and source recovery. Semantic grounding,
faithfulness, evidence sufficiency, and citation precision and recall require
separate evaluation.

[`diagnose_retrieval_classification(classification_rows, retrieval_rows)`](../src/evaluation/diagnostics.py)
retains the full planned workload. Group assignment checks `not_attempted`,
`unresolved_inference`, `source_unavailable`, and `retrieval_unobserved` in
that order, then assigns `hit_correct`, `hit_incorrect`, `miss_correct`, or
`miss_incorrect`. Hit and miss conditional accuracy use valid predictions
with known sources and observed retrieval. The result reports exclusive
exclusion counts, keeps excluded rows, and gives `None` for an empty
conditional group. The groups describe observed outcomes on the historical
pilots. They cannot establish a causal contribution from retrieval.

### Frozen B2 replay

The [learning notebook](../notebooks/06_evaluation.py) retains 12 classification
cells and R1–R13. It uses the same selected attempt for classification,
retrieval, and citation, verifies source module paths, and checks each
selected index against the original checkpoint rows. It verifies the
ordered document IDs, recorded ranks and counts, and the Top-5 budget
against the two checkpoints and the frozen report. The raw attempts remain
available for later evaluation. Both runs used the pinned cached ViWikiFC
gold and made zero model or retriever calls. All four classification
reproductions passed before and after the refactor.

| Published B2 aggregate | Gemini | Qwen |
| --- | ---: | ---: |
| Selected records / source available | 30 / 30 | 30 / 30 |
| Hits@5 / Hit@5, all and available | 29 / 29/30 | 29 / 29/30 |
| Mean returned documents | 5 | 5 |
| Citation-valid count / rate | 30 / 1.0 | 30 / 1.0 |
| Raw cited IDs | 26 | 33 |
| Hit@5 by gold label (SUPPORTED, REFUTED, NEI) | 10/10, 10/10, 9/10 | 10/10, 10/10, 9/10 |

| Derived from frozen attempts or stored record diagnostics | Gemini | Qwen |
| --- | ---: | ---: |
| Raw attempts / selected valid predictions | 32 / 30 | 30 / 30 |
| Hits@1 / Hits@3 | 22 / 29 | 22 / 29 |
| Hit@1 / Hit@3 | 22/30 / 29/30 | 22/30 / 29/30 |
| MRR@1 / MRR@3 / MRR@5 | 22/30, 5/6, 5/6 | 22/30, 5/6, 5/6 |
| Eligible source citation predictions / source cited | 24 / 21 | 22 / 18 |
| Source citation hit rate | 21/24 | 18/22 |
| Mean distinct cited documents per valid prediction | 26/30 | 33/30 |
| Hit correct / hit incorrect | 22 / 7 | 22 / 7 |
| Miss correct / miss incorrect | 0 / 1 | 1 / 0 |
| Accuracy given hit / given miss | 22/29 / 0/1 | 22/29 / 1/1 |
| Diagnostic exclusions | 0 | 0 |

The replay compared published counts and record IDs exactly, checked
per-record ranks, retrieval order, citations and correctness, and used
`1e-12` relative and absolute tolerances for rates. The additional metrics
were evaluated against the expected values and recomputed independently
from the frozen record diagnostics where recorded fields supported them.

| Command or check | Result | Exit code |
| --- | --- | ---: |
| `python -m pytest -q --tb=short tests/test_retrieval_metrics.py tests/test_citation_metrics.py tests/test_diagnostics.py` | 54 passed, including 50 new cases | 0 |
| `python -m pytest -q --tb=short` | 207 passed, including the previous 157 | 0 |
| `python -m marimo check --strict notebooks/06_evaluation.py`, before refactor | One repeated private import alias in the synchronized notebook | 1 |
| Same Marimo static check, after refactor | Passed | 0 |
| Offline headless notebook replay before and after | Four classification and two retrieval comparisons passed in each run | 0 / 0 |
| B1 recovery and B2 canonical SHA-256 verification | 5 B1 and 3 B2 hashes matched | 0 |
| `git diff --exit-code f433f13 -- experiments/results` | Tracked results match the phase baseline | 0 |

For headless replay, use the cached pinned dataset and the procedure above
with both `classification_equivalence_passed` and
`retrieval_equivalence_passed` asserted.

## Phase 1.6.5.4 shared resource and reliability evaluation

[`evaluate_resources(attempts)`](../src/evaluation/resource_metrics.py)
uses the shared first-valid selection and reports input, output, thinking,
and total tokens, retrieval and generation calls, inference latency, and
pipeline time. All-attempt accounting includes failures and any attempts
recorded after success. The failed scope includes every non-`ok` attempt.
The selected-valid scope includes at most one attempt per record.

Observation rate uses all rows in the relevant population. Recorded totals
and observed means use present values. Observed zero counts as present.
The selected-valid mean uses observed selected-valid rows. Observed cost
per completed record divides the all-attempt recorded total by the number
of selected valid predictions. Observed failure cost share divides the
failed recorded total by the all-attempt recorded total. Undefined means
and ratios return `None`. Missing observations remain visible in the
counts, and a field with no observations has an undefined recorded total.
Counts require nonnegative integers and accept integral-valued floats.
Durations accept nonnegative fractional seconds. Nonfinite values other
than numeric NaN, boolean values, and strings are invalid. Thinking and
total tokens retain the provider's recorded values and missingness.
Provider token accounting can differ.

B1 uses protocol-derived counts of zero retrieval calls and one generation
call per recorded attempt. These count method invocations. Provider
transport requests are outside that accounting. B1 pipeline timing remains
missing. B2 uses recorded calls and timing. Inference and pipeline latency
are summarized separately with mean, max, and linearly interpolated
p50, p90, and p95 in both all-attempt and selected-valid populations.
Observed seconds per completed record measures recorded consumption.
End-to-end latency requires its own observation.

[`evaluate_session_resources(sessions)`](../src/evaluation/resource_metrics.py)
takes one row per unique session ID. It tracks observed and missing batch
and model-load times separately. Recorded sums exclude gaps between
sessions. The B1 Gemini recovery report lacks resume batch time, so its
reported batch sum covers only the initial session. B2 session identities,
attempt counts, and timing fields were checked against the original
checkpoint sessions and frozen evaluation.

[`evaluate_reliability(gold, attempts)`](../src/evaluation/reliability_metrics.py)
validates the full history and uses the committed classification evaluator
for first-attempt and first-valid outcomes. Not-attempted records and
unresolved attempts remain separate. An incorrect valid verdict still
counts as a successful inference. Recovery means a valid prediction
following a failed first attempt. It divides recovered records by records
whose first attempt failed. Attempt coverage, first success, final
completion, and both accuracy rates use the planned workload. Attempt
failure rate uses all recorded attempts. The five identities partition
planned, attempted, valid, first-failed, and total-attempt populations.
B1 Qwen's frozen `completion_rate` is attempt coverage, which was 30/30.
Its final valid completion was 29/30.

### Historical replay

The notebook passed the classification, retrieval, and resource replay
before and after refactoring. It matched the complete B1 Qwen usage table,
the original B1 Gemini initial usage, the B1 Gemini consolidated reliability
counters, and the frozen B2 reliability and resource aggregates. B1 Gemini
consolidated resource statistics were derived independently from the
original attempt files. Additional reliability rates, selected-valid
accounting, and latency percentiles were verified from the recorded
attempts. Counts and identifiers were exact. Floating-point comparisons
used relative and absolute tolerances of `1e-12`.

| Metric | B1 Gemini | B1 Qwen | B2 Gemini | B2 Qwen |
| --- | ---: | ---: | ---: | ---: |
| Planned and unique attempted, each | 30 | 30 | 30 | 30 |
| Total attempts | 31 | 30 | 32 | 30 |
| Failed attempts | 1 | 1 | 2 | 0 |
| Additional attempts | 1 | 0 | 2 | 0 |
| First valid / final valid | 29 / 30 | 29 / 29 | 28 / 30 | 30 / 30 |
| Recovered / unresolved | 1 / 0 | 0 / 1 | 2 / 0 | 0 / 0 |
| First correct / final correct | 17 / 18 | 13 / 13 | 21 / 22 | 23 / 23 |
| Recovery rate | 1 | 0 | 1 | Undefined |
| Recorded input / output tokens | 5868 / 1685 | 6195 / 1991 | 19637 / 2168 | 19454 / 2184 |
| Recorded total tokens / missing observations | 7553 / 1 | 8186 / 0 | 21805 / 2 | 21638 / 0 |
| Selected-valid total tokens | 7553 | 7919 | 21805 | 21638 |
| Retrieval / generation calls | 0 / 31 | 0 / 30 | 32 / 32 | 30 / 30 |
| Recorded inference seconds | 22.145268195006793 | 38.944911743001285 | 25.68715685600182 | 41.61022950399638 |
| Recorded pipeline seconds | Missing | Missing | 26.524707757031138 | 42.17749733301753 |
| Sessions | 2 | 1 | 3 | 1 |
| Recorded batch seconds | 11.062832136998622 | 39.076946999997745 | 26.532805894006742 | 42.185462269997515 |
| Sessions missing batch time | 1 | 0 | 0 | 0 |
| Recorded model-load seconds | Missing | 38.723642913999356 | Missing | 3.196229257999221 |
| Sessions missing model-load time | 2 | 0 | 3 | 0 |

The four runs cover 120 experiment-record pairs from the same 30 claims.
They contain 123 raw attempts, four failed attempts, three recovered
records, 119 final valid predictions, and one unresolved attempted record.
The replay used cached pinned gold and made zero model or retriever calls.

| Command or check | Result | Exit code |
| --- | --- | ---: |
| `python -m pytest -q --tb=short tests/test_resource_metrics.py tests/test_reliability_metrics.py` | 23 passed | 0 |
| `python -m pytest -q --tb=short` | 230 passed, including the previous 207 | 0 |
| `python -m marimo check --strict notebooks/06_evaluation.py` | Passed before and after | 0 / 0 |
| Headless `app.run()` with all three equivalence flags asserted | Passed before and after | 0 / 0 |
| SHA-256 verification and `git diff --exit-code 44e98f3 -- experiments/results` | Five B1 and three B2 hashes matched. Tracked results match the baseline. | 0 |

## Phase 1.6.5.5 unified evaluation report

The [shared reporting module](../src/evaluation/reporting.py) consumes the
existing evaluator summaries. Schema `1.1` preserves the ten top-level
sections `schema_version`, `metadata`, `classification`, `retrieval`,
`citation`, `diagnostics`, `resources`, `reliability`, `provenance`,
and `limitations`. Resource summaries retain `attempt_level`,
`latency_distribution`, and `session_level`.

- `build_evaluation_report(...)` takes keyword arguments for the evaluator
  summaries, metadata, the ordered evaluated workload, optional fingerprint
  references, provenance, and limitations. Latency input keys are
  `(field, scope)` pairs. The result owns its JSON-compatible containers and
  presents latency as nested dictionaries by field and scope.
- `validate_evaluation_report(report, *, workload_ids=None, fingerprint_references=None)`
  checks schema and aggregate invariants with explicit exceptions. Provide
  independently established workload IDs and fingerprint references when
  available.
- `normalize_json_value(value)`, `serialize_evaluation_report(report)`, and
  `fingerprint_evaluation_report(report)` copy values into JSON types, encode
  the payload deterministically, and compute SHA-256 of those bytes.
- `verify_artifact_integrity(repository_root, artifact_root, references, expected)`
  takes an exact trusted path allowlist. References carry repository-relative
  paths and an explicit raw-file or canonical-JSON hash kind. The verifier
  checks path containment, digest format and value, and raw file sizes when
  supplied.

Retrieval, citation, and diagnostic applicability is declared separately.
Applicable sections carry metric summaries. A non-applicable section carries
`applicable: false`, a nonempty reason, and null metrics. For B1, retrieval,
citation, and diagnostic metrics are non-applicable, retrieval calls are a
protocol-derived observed zero, and pipeline timing is missing. Undefined
statistics retain null values within applicable sections. Retrieval
observation counts and classification success counts have independent
denominators.

Validation checks exact workload order and unique IDs, referenced prompt,
dataset and pilot fingerprints, count partitions and cross-evaluator
agreement, resource observation populations and totals, latency and session
counts, retrieval depth and scope bounds, citation population and eligibility,
and diagnostic counts and exclusions. Counts and identifiers compare
exactly. Floating-point comparison uses `1e-12` relative and absolute
tolerances. Aggregate validation checks internal consistency. Historical
replay also checks selected attempt indices against the frozen raw rows and
against the classification, retrieval, and resource selections.

Schema `1.1` adds `metadata.retrieval_configuration` and
`provenance.evaluation_source`. The historical adapter preserves the
published model and retrieval configurations, report timestamps, and
session source and environment metadata. The four historical configurations
retain Gemini's explicit B1 temperature and omitted B2 temperature, and
Qwen's 256-token B1 and 512-token B2 generation limits. Historical unknown
source revisions remain unknown. Evaluation provenance uses the existing
preflight utility and identifies the observed Git HEAD and dirty state, a
verified source manifest, or an unknown source. Source context can affect
the fingerprint. Volatile build timestamps and machine-specific absolute
paths are omitted. A reader that enforces the prototype's `1.0` version
needs to recognize `1.1`.

The internal serialization convention uses UTF-8, unescaped Unicode,
sorted keys, compact separators, and `allow_nan=False`. It converts
tuples, supported NumPy arrays and scalar types to JSON types, and
`pandas.NA` to null. NumPy floating scalars use native Python float
precision. Non-finite numbers, non-string keys, and unsupported objects
raise errors. JSON round-trips and insertion-order independence are tested.
The report manifest holds the byte size and SHA-256 outside the payload.
Artifact digests, prompt and pilot fingerprints, and report fingerprints
serve distinct purposes. The notebook keeps reports and manifests in memory.

### Historical replay and fingerprints

All four reports matched the frozen metrics. The workload covers 120
experiment-record pairs across the same 30 development claims, with 123 raw
attempts, 119 final valid predictions, 76 correct predictions, four failed
attempts, three recoveries, one unresolved attempted record, and seven
historical sessions. The replay verified ten artifact references covering
nine unique files, all nine raw hashes, and three separate canonical B2
hashes. It used cached pinned gold and performed zero new model or retrieval
calls. The historical configurations and repeated pilot workload limit
comparative claims. Citation validity measures the recorded ID contract.

The first local prototype replay exposed a 62-character B2 Gemini raw digest
in U8. The checkpoint bytes matched commit `69dc025` and the canonical
checkpoint digest matched the published evaluation. The notebook reference
had omitted two characters and was corrected to
`c0d1be70a2084f6bf16e136ccb9167aaee8bc2b538b0873ff74f08cd599d3d94`.
The corrected prototype matched all four observed Molab sizes and digests
exactly. Projecting the shared reports onto the prototype's fields and
version reproduced its exact bytes. The full refactored fingerprints below
include the two new fields and the observed dirty evaluation checkout at
`69dc025`.

| Experiment | Prototype bytes | Prototype SHA-256 | Schema 1.1 bytes | Schema 1.1 SHA-256 |
| --- | ---: | --- | ---: | --- |
| B1 Gemini | 9334 | `ccf1ae72e0ee89eb1ed8f512192b4a1f0b7578e8696c786026e71b5acb47a955` | 9464 | `aaf0d267e3ca20751b3e039c706a180c6ec1d3e45ed5934aebabb920f64001b8` |
| B1 Qwen | 8682 | `a6e3dded7574c394e1aa0b9526cb4300913d3ee981eb7dbec753162f90f20353` | 8812 | `9bd8990f298740813c54a496dec336fdec9b396862ad6ced00467a7cd1fe719f` |
| B2 Gemini | 12607 | `80afc42eb7448e683e371f746c56fff95de14a86545b2f929682ba01854b0c79` | 12920 | `d9efaaf30ed2f565d4e2556db9849ebf16de41a333e11aac3d5cc85c32da99c2` |
| B2 Qwen | 11493 | `ba783f85b6f71cca87c5a64631d03ae1b07a88be0075dbf400f4934aad8cd695` | 11806 | `f1feb5af46c76998b18996817cec5f3f52bcaf60ff46c01cae285eb2563335d1` |

| Command or check | Result | Exit code |
| --- | --- | ---: |
| `python -m pytest -q --tb=short tests/test_reporting.py` | 55 passed, including validation under `python -O` | 0 |
| `python -m pytest -q --tb=short` | 230 baseline tests and 285 after refactor | 0 / 0 |
| `python -m marimo check --strict notebooks/06_evaluation.py` | Passed before and after refactor | 0 / 0 |
| Offline `app.run()` with all four equivalence flags asserted | Passed for the corrected prototype and the shared report | 0 / 0 |
| `git diff --exit-code 69dc025 -- experiments/results` | Tracked artifacts match the phase baseline | 0 |

## Phase 1.6.5.6 offline reproduction and freeze

The freeze used the clean, detached source revision
`ef43e67c9fddfc0f997e838cf794d88d19d13ab6`. Both runs used the committed
notebook and reporting module in an isolated local checkout and recorded
Git provenance with `dirty: false`. The working checkout's untracked ZIP
stayed in place. The replay read the cached ViWikiFC revision
`0089cbaac1a58458893b11c5cc067c4a37843f8c` with both Hugging Face offline
flags enabled. Both processes used the same cache and the same project
interpreter and dependencies.

| Environment | Version |
| --- | --- |
| Operating system and Git | Windows 10 build 19045, Git 2.51.0.windows.1 |
| Python | 3.13.11 |
| Marimo and pytest | 0.26.1, 9.2.0 |
| Datasets and Hugging Face Hub | 5.2.0, 2.7.0 |
| pandas, NumPy, and PyArrow | 3.1.2, 2.5.5, 26.0.1 |
| scikit-learn, SciPy, and Pydantic | 1.10.0, 1.18.1, 2.14.4 |

Both Python processes returned the four equivalence flags as `True`.
Experiment identifiers, normalized content, canonical UTF-8 bytes, sizes,
and SHA-256 digests matched exactly before export. The [frozen manifest](../experiments/results/evaluation/historical_dev_pilot_v1/manifest.json)
records report schema versions, file sizes, digests, source revision,
pilot identity, and the historical artifact references. The exported
files passed shared schema validation and canonical byte comparison on
readback. The nine historical raw file hashes and three B2 canonical JSON
hashes matched before replay and again after export.

| Frozen report | Schema | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [b1_gemini.json](../experiments/results/evaluation/historical_dev_pilot_v1/b1_gemini.json) | 1.1 | 9465 | `b288f36892c1cc50f27e35e609a4d133c73b468c437896ebb859f67557c36d3e` |
| [b1_qwen.json](../experiments/results/evaluation/historical_dev_pilot_v1/b1_qwen.json) | 1.1 | 8813 | `b56dcb791199e74d9e1ef959b24d1d94cb11402b1c9805599caa344d131eab2d` |
| [b2_gemini.json](../experiments/results/evaluation/historical_dev_pilot_v1/b2_gemini.json) | 1.1 | 12921 | `967e8470c1b01ed331139a015bee10b2c11a9d9d8ec4061c6a2f689353b6d5e7` |
| [b2_qwen.json](../experiments/results/evaluation/historical_dev_pilot_v1/b2_qwen.json) | 1.1 | 11807 | `54bde210fbf2213ecf8000da0f83304941c6bcb8225002689305ebfb256ed022` |

The four experiments cover 30 unique development claims and 120
experiment-record pairs. They contain 123 raw attempts, 119 final valid
predictions, 76 correct predictions, four failed attempts, three recovered
records, and one unresolved attempted record. Seven historical sessions
and ten artifact references cover nine unique historical files.

| Command or check | Result | Exit code |
| --- | --- | ---: |
| `git rev-parse HEAD` and `git status --porcelain --untracked-files=normal` in the isolated checkout | Expected SHA and empty status before and after both replays | 0 |
| `python -m pytest -q --tb=short` | 285 passed, including all ten artifact cases | 0 |
| `python -m marimo check --strict notebooks/06_evaluation.py` | Passed with a local user-config access warning | 0 |
| Historical raw and canonical artifact verification | Nine raw and three canonical digests matched | 0 |
| Two independent offline `app.run()` processes | Four flags passed in each process and all four reports reproduced byte for byte | 0 / 0 |
| Frozen export and disk readback | Five files written. All four reports matched the manifest, and historical digests matched again. | 0 / 0 |
| `git diff --exit-code ef43e67 -- experiments/results/b1 experiments/results/b2` | Historical files match the source baseline | 0 |

### Reproduce the freeze

Use a clean checkout at the full source revision above and the project
environment versions listed here. Keep the historical files in their
recorded byte form, including the CRLF bytes in the five recovered B1
files. Git's line-ending conversion can change raw hashes. Use the pinned
local dataset cache. If the normal cache is read-only, copy the existing
pinned cache directory to a writable cache and set `HF_DATASETS_CACHE`.
Run the tests and static check above from the clean source checkout.

In PowerShell, point `FROZEN_REPORTS_DIR` at the published folder in a
separate checkout. The loop launches two Python processes and checks each
against the same saved bytes and manifest.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:VIWIKIFC_REPO_ROOT = (Get-Location).Path
$env:FROZEN_REPORTS_DIR = '<absolute path to historical_dev_pilot_v1>'
foreach ($replay in 1..2) {
    @'
import hashlib
import json
import os
import runpy
from pathlib import Path

folder = Path(os.environ["FROZEN_REPORTS_DIR"])
manifest = json.loads((folder / "manifest.json").read_bytes())
_, state = runpy.run_path("notebooks/06_evaluation.py")["app"].run()
for section in ("classification", "retrieval", "resource", "unified"):
    assert state[f"{section}_equivalence_passed"] is True
assert state["unified_serialized_reports"].keys() == manifest["reports"].keys()
for name, entry in manifest["reports"].items():
    saved = (folder / entry["filename"]).read_bytes()
    assert state["unified_serialized_reports"][name] == saved
    assert hashlib.sha256(saved).hexdigest() == entry["sha256"]
    assert len(saved) == entry["size_bytes"]
'@ | python -
    if ($LASTEXITCODE -ne 0) { throw "Offline replay $replay failed" }
}
```

The freeze establishes reproducibility of the recorded evaluation with
the pinned inputs and clean source provenance. It made zero new model or
retriever calls. The results are preliminary development-pilot measurements
on repeated claims with historically different configurations. Retrieval and
citation diagnostics describe recorded outcomes and ID checks. They cannot
establish semantic grounding or causal effects.

## Source snapshot workflow for future runs

1. Use the local Git repository as the source of truth. Make Codex edits in
   the local checkout, run the checks, and review the diff before committing.
   Export from the approved commit in a clean checkout. If the working
   checkout has other changes, use a clean worktree at the approved full SHA.
2. With the project's prepared Python environment, run the following from
   that checkout. Put output outside the checkout to keep its status clean.
   The exporter uses Git's archive of the observed full commit and writes a
   JSON manifest next to the ZIP.

   ```powershell
   python scripts/check_reproducibility.py --export-source ../viwikifc-snapshot.zip
   ```

3. Keep the exported ZIP and manifest together. Extract the ZIP in Molab
   and place its matching `viwikifc-snapshot.manifest.json` in the extracted
   repository root under the name `source_manifest.json`. To verify the ZIP
   bytes in the runtime as well, keep the ZIP under its original basename in
   that same root. Set `VIWIKIFC_REPO_ROOT` to the extracted root when
   needed. Open the notebook from the snapshot and use a fresh kernel.
4. From the extracted root, run `python scripts/check_reproducibility.py
   --source-only` before opening inference controls. The B2 notebook checks
   its imports against the selected root and records source and runtime
   metadata before each inference session. Archive the manifest and source
   verification output alongside the experiment artifacts.
5. Download and archive the original Molab artifacts after the run. Sync any
   necessary Molab code edits back into local Git before further refactoring.
   Review those edits and export a fresh snapshot for subsequent experiments.

| Source origin | What it verifies |
| --- | --- |
| `git` | Full SHA observed at Git HEAD and working-tree dirty status, when readable. |
| `snapshot (manifest verified)` | Extracted Python files under `src/`, `scripts/`, and `notebooks/` plus project configuration match the exported manifest. The report records the archive hash, manifest hash, and whether the ZIP was present and verified. |
| `manual (unverified)` | A caller supplied a full SHA without Git or a verifiable manifest. |
| `unknown` | The runtime has no source identity evidence. |

The local export is the trust reference for the manifest. Snapshot verification
covers on-disk files and, when supplied, the ZIP bytes. Runtime edits to live
cells, previously loaded bytecode, installed packages, and model weights fall
outside these hashes. Runtime package versions and the prompt and dataset
fingerprints provide separate checks. Original B2 session records retain their
unknown source identity.

## Open research questions for Phase 1.6.7 and Phase 2

- **Observed.** Both B2 backbones recovered the dataset source for 29/30 claims
  on a balanced development pilot. Source Hit@5 measures source recovery.
  Semantic evidence sufficiency and dependent multi-hop suitability on
  ViWikiFC remain unverified. Use a larger formal benchmark to estimate performance.
- **To investigate.** Analyze retrieval errors, reasoning errors, and
  evaluation scope mismatch separately. In particular, compare the scope of
  ViWikiFC's NEI gold label with the B2 prompt's restriction to retrieved
  evidence. A contribution from label scope mismatch is a hypothesis.
- **Comparability.** Historical B1 and B2 used different backbone settings.
  A direct estimate of retrieval's effect requires matched settings and a
  common evaluation protocol. These observations leave the D-CCAR methodology
  in place pending the planned investigations.
