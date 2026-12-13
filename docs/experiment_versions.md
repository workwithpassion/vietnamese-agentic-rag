# Experiment versions and reproducibility

This note records the version changes and environment differences identified after
Phase 1.6.1. It distinguishes the current Windows lockfile from versions observed in
the saved Molab runs.

## Changes to the notebooks

- `00_llm_inference.py` loads both the Qwen tokenizer and model from revision
  `b968826d9c46dd6066d109eabc6255188de91218`, the same pin used by the shared client.
  The verified model is `Qwen/Qwen3-8B`. Generation settings are unchanged.
  The standalone notebook retains its FP16 fallback, so verify BF16 before
  comparing a new run with the historical Qwen run.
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
