# Vietnamese Agentic RAG

This project studies Dependency-Aware Claim Coverage-Guided Adaptive Retrieval
(D-CCAR) for Vietnamese multi-hop fact verification. The research aims to
evaluate whether tracking dependencies between subclaims and retrieving more
evidence when coverage is incomplete improves verification compared with
direct LLM, naive RAG, and iterative RAG baselines.

The local stack uses VS Code, Python 3.13.11, uv, and Marimo. The planned experiments
use Datasets, pandas, NumPy, rank-bm25, scikit-learn, matplotlib, Pydantic, and
python-dotenv. Gemini inference uses google-genai 2.31.0. Development tools are
pytest and Ruff; the Qwen GPU stack is optional and is not installed by default.

## Repository structure

| Path | Purpose |
| --- | --- |
| `data/` | Raw data, processed data, and annotations |
| `notebooks/` | Environment check and planned research notebooks, including `05_d_ccar.py` |
| `src/llm/` | Shared inference contract, schemas, Gemini client and optional Qwen client |
| `src/` | Source import probe and planned research components |
| `experiments/` | Experiment configurations, results, and local runtime logs |
| `docs/` | Literature, papers, and research report |
| `scripts/`, `tests/` | Environment checks, future helper scripts, and tests |

## Local setup and verification

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these
commands from the project root in the VS Code terminal:

```powershell
uv python install 3.13.11
uv lock --check
uv sync --locked
uv run python scripts/check_environment.py
uv run marimo check notebooks/00_environment_check.py
uv run ruff check scripts/check_environment.py
```

Open the environment notebook in your browser:

```powershell
uv run marimo edit notebooks/00_environment_check.py
```

Check the environment table and click **Run Smoke Test**. The expected output
is **10**.

## Phase 1.4B: Molab environment notebook

The original `notebooks/00_environment_check.py` is preserved. Run the new
notebook from the repository root:

```powershell
uv run marimo edit notebooks/00_molab_environment.py
uv run marimo check notebooks/00_molab_environment.py
uv run ruff check notebooks/00_molab_environment.py src/retrieval/environment_probe.py
uv run pytest -q tests/test_molab_environment.py
```

Local Python is pinned to 3.13.11 in `.python-version`. The project and Molab
notebook accept Python `>=3.13,<3.14`; version checks compare major/minor only.

The notebook reports Python 3.13 compatibility, OS/architecture, logical CPUs,
physical RAM, NVIDIA GPU information (when `nvidia-smi` works), and import status
plus installed versions for the original nine research dependencies. The local
`scripts/check_environment.py` also checks the newly added Gemini SDK.
Missing dependencies or hardware queries are reported rather than silently passed.

### Manual Molab source checks

1. Open [Molab](https://molab.marimo.io/) and import/upload
   `notebooks/00_molab_environment.py` into a Python server session. If the UI
   offers no local notebook import, create a notebook and transfer the code cells
   from this file into its editor. Do not use a WebAssembly preview. See the
   [Molab guide](https://docs.marimo.io/guides/molab/).
2. Use Python 3.13 (local target: 3.13.11). The notebook declares its nine dependencies in inline script
   metadata; if any imports fail, install those packages through Molab's package
   manager and rerun the environment cell. No GPU packages are needed.
3. Transfer repository source separately; importing a notebook does not imply a
   repository clone. For a minimal snapshot, create a ZIP locally containing the
   current `pyproject.toml` and `src/retrieval/environment_probe.py`, preserving
   their relative paths. Upload that trusted ZIP through Molab's file sidebar.
   Extract it in a temporary notebook cell, replacing the example paths:

   ```python
   from zipfile import ZipFile

   with ZipFile("/path/to/source-snapshot.zip") as snapshot:
       snapshot.extractall("/path/to/source-snapshot")
   ```

   Do not include `.env`, credentials, `.venv`, datasets, or model weights.
   Enter `/path/to/source-snapshot` in **Repository root**. The same field accepts
   a complete repository uploaded and extracted with its directory structure intact.
4. If the snapshot has no `.git`, optionally enter the original full commit SHA
   (obtain locally with `git rev-parse HEAD`). The report labels it as manual and
   unverified; otherwise SHA is `unknown`. Git checkouts report HEAD and whether
   the working tree is dirty. HEAD alone does not identify uncommitted edits.
5. Click **Run Source Import Test**. Expect `import_test.status: "ok"` and
   `Repository source import successful.` This tests an actual import from the
   selected source directory in a fresh Python interpreter; it makes no network call.
6. Review Python compatibility, all nine import results, RAM/GPU status and source
   status, then click **Download JSON environment report**. Keep the JSON as real
   cloud execution evidence. After changing source/root, click the test again;
   after installing packages or changing hardware, rerun the environment cell.

For normal source imports from the repository root (local or extracted snapshot),
add its `src` directory explicitly; no editable package install is assumed:

```python
import sys
from pathlib import Path

repository_root = Path.cwd()  # Or the absolute path to the extracted snapshot.
sys.path.insert(0, str(repository_root / "src"))
from retrieval.environment_probe import check_connection

print(check_connection())
```

The notebook needs no source upload for hardware/dependency checks or JSON export;
the source test remains `not_run` until requested. RAM is host-visible physical
memory, which may exceed a container quota. An unavailable `nvidia-smi` means GPU
availability is unknown, not proof that no GPU exists. Imports do not verify GPU
computation. Cloud versions may differ from local `uv.lock`; the report records
actual installed versions, and the inline dependencies are intentionally unpinned.

The supplied `experiments/results/setup/molab_environment_report.json` records
successful cloud hardware/dependency checks, but its source import test is
`not_run` and its source SHA is unknown. Execution of the shared clients is
recorded separately by the integration reports below.

## Phase 1.4: shared LLM inference

### Historical evidence and verified configurations

The supplied standalone reports `qwen3_8b_smoke_test.json` and
`gemini_smoke_test.json` each record 3/3 correct Vietnamese verification cases
with valid JSON. They are preserved as historical evidence. These are tiny smoke
tests, not a benchmark, and do not establish general fact-verification accuracy,
multi-hop reasoning performance, or successful execution of the new shared clients.

| Setting | Qwen | Gemini |
| --- | --- | --- |
| Requested model | `Qwen/Qwen3-8B` | `gemini-3.5-flash-lite` |
| Revision | `b968826d9c46dd6066d109eabc6255188de91218` | Actual model version recorded from each API response |
| Runtime | CUDA, BF16; no FP16/CPU fallback | Gemini Developer API |
| Thinking | Disabled | `minimal`, thoughts not included |
| Temperature | 0.7 | 1.0 |
| Sampling | top-p 0.8, top-k 20, min-p 0.0 | Provider defaults for unspecified sampling fields |
| Seed | 42, reset before each generation | Unavailable; no seed claimed |
| Output limit | 256 new tokens | 1024 output tokens |
| Timeout/retries | No extra retry wrapper | 60000 ms, one total attempt |
| Grounding | No external evidence retrieval | Disabled; no tools configured |

Both providers reuse the same three historical cases. Their original
provider-specific system prompts are retained in `scripts/smoke_test_llm.py`;
the Gemini native JSON Schema path and Qwen prompted JSON path remain distinct.

Observed Molab versions from the preserved reports:

| Dependency | Observed version |
| --- | --- |
| Python | 3.13.11 |
| PyTorch / CUDA | `2.11.0+cu130` / `13.0` |
| Transformers | 5.20.1 |
| Accelerate | 1.16.0 |
| huggingface-hub | 2.2.0 |
| safetensors | 0.8.0 |
| google-genai | 2.31.0 |
| Pydantic | 2.14.1 |
| Marimo | 0.26.1 |

The reported GPU is an NVIDIA RTX PRO 6000 Blackwell Server Edition. GPU inference
was recorded in BF16. These are observed historical versions, not measurements
from the current Windows environment. New integration reports record installed
versions again; the default local Pydantic version may differ.

The table above records historical settings. The current smoke notebooks use
the shared configurations from the repository source. Qwen pins the historical
model revision, requires BF16, and uses a 512-token limit. Gemini leaves sampling
to the provider. See [experiment versions and reproducibility](docs/experiment_versions.md)
for the Phase 1.6.3 settings and how to compare experimental runs.

### Local setup and API key handling

```powershell
uv lock --check
uv sync --locked
uv run python scripts/check_environment.py
uv run pytest -q
uv run ruff check src/llm scripts/smoke_test_llm.py scripts/check_environment.py tests/test_llm.py
uv run marimo check notebooks/00_environment_check.py notebooks/00_molab_environment.py notebooks/00_llm_inference.py notebooks/00_gemini_inference.py notebooks/00_shared_integration_check.py
```

Default sync installs the Gemini SDK and CPU-safe research/dev dependencies.
The Linux-only `qwen` extra declares the observed GPU package versions and CUDA
wheel index; it is not part of default sync. Do not run an extra sync in a tested
Molab runtime just to upload source: retain the existing matching GPU packages.
The Qwen standalone notebook is intended for a Linux GPU session, not Windows.
No setup command downloads model weights; `QwenClient.load()` explicitly may do so.

For Gemini, set `GEMINI_API_KEY` in the process environment using the cloud's
secret mechanism, or enter it locally without placing it in terminal history:

```powershell
$geminiSecret = Read-Host 'GEMINI_API_KEY' -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', $geminiSecret).Password
Remove-Variable geminiSecret
```

The clients do not automatically read `.env` files. If using a local ignored
`.env`, explicitly call `load_dotenv()` in your own runner. `.env.example` has an
empty placeholder only. Do not paste a real key into notebook cells or reports.
Remove the session key when finished with `Remove-Item Env:GEMINI_API_KEY`.

### Client usage from a repository root or uploaded snapshot

```python
import sys
from pathlib import Path

repository_root = Path.cwd()  # Replace with the extracted snapshot root on Molab.
sys.path.insert(0, str(repository_root / "src"))
sys.path.insert(0, str(repository_root))

from llm import GeminiClient, QwenClient, VerificationResult
from scripts.smoke_test_llm import VERIFICATION_PROMPTS

client = GeminiClient()  # No request and no key read during construction.
# Alternative in a matching GPU runtime only:
# client = QwenClient().load()  # Explicitly downloads/loads the pinned model once.

result = client.generate_structured(
    "Phát biểu: Nguyễn Du là tác giả Truyện Kiều.\n\n"
    "Bằng chứng:\nE1: Truyện Kiều do Nguyễn Du sáng tác.",
    VerificationResult,
    system_prompt=VERIFICATION_PROMPTS[client.provider],
    allowed_evidence_ids={"E1"},
)
print(result.to_dict())
```

`generate_text()` returns the same normalized envelope without schema validation.
For Qwen structured generation, include the desired JSON format in the prompt,
as in the historical verification prompt; its schema argument validates the
completion after generation, rather than applying constrained decoding.

`InferenceResult` exposes provider, requested/actual model, model revision, status,
raw generated text, token counts, latency, finish reason, safe error type/code and
validated `parsed` output. Unavailable values remain `None`. It stores generated
text, not SDK HTTP objects or exception messages. Qwen latency covers synchronized
generation; Gemini latency covers the SDK call, so their scopes differ.
Qwen finish reason is inferred from generated EOS/length; unavailable thinking
token counts remain `None` even though thinking is disabled. Token totals for
Gemini are taken only from SDK metadata, not reconstructed.

Only `status == "ok"` with a validated `parsed` result is a prediction. Invalid
JSON/verdicts/evidence IDs return `invalid_output`; empty responses and unfinished
generations have separate statuses. API errors, timeouts and HTTP 429 are recorded
as errors. None of these failures is converted to `NEI`. Valid `NEI` requires
empty evidence IDs; `SUPPORTED`/`REFUTED` require at least one supplied evidence ID.
The schema checks format and evidence references, not factual correctness.

### Shared smoke test and manual Molab workflow

Select the provider explicitly. These commands perform real inference:

```powershell
uv run python scripts/smoke_test_llm.py --provider gemini
```

In a matching Molab GPU runtime, run with that runtime's Python instead of replacing
its packages with a new environment:

```bash
python /path/to/vietnamese-agentic-rag/scripts/smoke_test_llm.py --provider qwen
```

Both commands default to unique
`experiments/results/setup/<provider>_shared_integration_<timestamp>.json` files.
`--output <new-path>` selects a destination; existing files are refused.
`--source-sha <full-40-character-SHA>` labels an uploaded snapshot revision as
manual/unverified. Otherwise the report records Git HEAD/dirty state when available
or an unknown revision. Exit code is 0 only when all three cases pass; failures
produce exit code 1 and a report. No provider/model fallback is performed.

To run interactively after manual upload:

1. Upload and extract a snapshot of the project that contains `src/` and `scripts/`.
   With a clean checkout, record the full SHA using `git rev-parse HEAD` before
   exporting the snapshot. Keep credentials, `.venv`, datasets and model weights
   outside the archive.
2. Run the source import check in `notebooks/00_molab_environment.py` with the
   extracted root. Store the downloaded environment report with a new run ID or
   date in the filename.
3. Open `notebooks/00_shared_integration_check.py` in the prepared runtime.
   Gemini uses the default CPU-safe dependencies and a separately configured API
   key. Qwen uses the prepared Linux CUDA/BF16 runtime and its GPU dependencies.
   When starting the editor with the CLI in that environment, use
   `marimo edit --no-sandbox notebooks/00_shared_integration_check.py` so the
   notebook uses the active runtime. Restart the kernel after replacing source.
4. Enter **Repository root** and the full **Snapshot commit SHA** if the
   upload lacks Git metadata. Leave SHA blank for a Git checkout to detect it
   automatically. Select a provider and click **Run shared smoke test**. Download
   the timestamped JSON to `experiments/results/setup/`.

Both shared clients passed their recorded Molab integration smoke tests.
[Gemini](experiments/results/setup/gemini_shared_integration.json) and
[Qwen](experiments/results/setup/qwen_shared_integration.json) each report 3/3
correct verdicts and 3/3 valid JSON cases. The source Git revision is unknown
in both reports, so the exact source commit used for those runs is unverified.

## Phase 1.5: ViWikiFC dataset exploration

The [Molab exploration report](experiments/results/dataset/viwikifc_dataset_exploration.json)
records **20,919 records** at dataset revision
`0089cbaac1a58458893b11c5cc067c4a37843f8c`. The train-derived corpus contains
**3,812 unique sentence documents**. Source evidence is present in this corpus
for **2,088/2,090 dev** records and **2,091/2,091 test** records.
The B0 majority-class baseline on test achieved **accuracy 0.3385939741750359**
and **macro-F1 0.1686316541622008**.

PairID encodes the gold label for all records. PairID collisions and inconsistent
evidence mappings were observed. The 30 pilot annotations remain LLM-assisted
drafts pending human review. The notebook verifies every sample-to-record mapping
against the mapping saved in the historical report before joining the draft.
Suitability for dependent multi-hop verification remains unverified.

For future baseline comparisons, use the same pinned dataset, official split
and ordered record IDs. Pass only the claim to Direct LLM prompts. Keep PairID,
gold verdicts and source document IDs in the data used for evaluation. When
recreating the pilot, verify all 30 archived sample-to-record mappings.

## Research status

Environment, dataset, BM25, B1/B2 and shared evaluation are implemented.
Historical B1/B2 pilot reports are frozen. Phase 1.6.6 is technically closed
with 120 recorded matched terminal tasks, four report-equivalent offline replays,
and completed independent technical review. Phase 1.6.7 was approved closed by
the researcher on 23/12/2026 (closure commit pending): source-only 21/30 correct
versus recorded Qwen B2 23/30, independently replayed. [Results and semantic review](docs/research/SOURCE_ONLY_RESULTS.md)
include post-hoc disputed-gold sensitivity and the evidence-only standard. B3, B4
and D-CCAR have exploratory offline prototypes; no live classification results yet.

For current handoff and research status, read
[context checkpoint](docs/research/CONTEXT_CHECKPOINT.md),
[roadmap](docs/research/ROADMAP.md), [decision log](docs/research/DECISIONS.md)
and [learning-first workflow](docs/research/WORKFLOW.md). Agent session
instructions are in [AGENTS.md](AGENTS.md). Historical reproduction and source
snapshot instructions remain in [experiment versions](docs/experiment_versions.md).

## Run the matched Qwen pilot on Molab

The matched pilot is complete. For the current frozen artifacts, use the cached
offline evaluator with both Hugging Face offline flags enabled:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_DATASETS_OFFLINE = '1'
$env:PYTHONPATH = 'src;.'
.venv/Scripts/python.exe -m scripts.evaluate_matched_pilot
```

The following records the original authorized execution procedure.

Upload and extract the current source tree with its directory structure intact,
including the frozen protocol at
[protocol.json](experiments/results/matched/matched_dev_pilot_v1/protocol.json).
Use a Python 3.13 Molab GPU runtime with BF16 CUDA and the project's locked Qwen
dependencies. Use a project directory on local storage that you can preserve
across sessions. From that directory, run:

```bash
PYTHONPATH=src:. python -m scripts.run_matched_pilot --provider Qwen \
  --protocol-sha256 cd442021c37ee683506c608fad73561cb4ca2f1a31f86cfeccaf2c1a9aba6807 --execute
```

For a Molab Python cell, set `root` to the extracted project directory and run:

```python
import os
import subprocess
import sys
from pathlib import Path

root = Path("/path/to/extracted/vietnamese-agentic-rag").resolve()
subprocess.run(
    [
        sys.executable, "-m", "scripts.run_matched_pilot",
        "--provider", "Qwen",
        "--protocol-sha256", "cd442021c37ee683506c608fad73561cb4ca2f1a31f86cfeccaf2c1a9aba6807",
        "--execute",
    ],
    cwd=root,
    env={**os.environ, "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])},
    check=True,
)
```

Keep the entire matched pilot directory for audit and resume. Each JSON line in
`execution.jsonl` contains a checksummed event. A session records the executing
source hashes, environment and model loading time. Started and terminal events
share the global execution index, provider, method and record ID. Terminal events
include the original inference fields and per-task metrics under `result`.
`generation_calls` counts entries into the client and
`generation_successful_calls` counts observed generation responses, including
responses that fail parsing. `transport_activity` records what was observable.
B1 records zero attempted and successful retrieval calls. Retrieved IDs and
documents are null, and retrieval evaluation metrics are inapplicable to B1.
Unavailable token counts are null. To use the shared resource evaluator,
flatten the terminal events for one provider and method and use
`execution_index` as the evaluator's chronological `attempt_index`.

Rerun the same command in the same directory to resume. Terminal results,
including failures, are skipped. To append tasks, a provider must match its
first recorded session's source file hashes, Python and platform identity,
package versions, GPU profile, and frozen client configuration. Qwen and Gemini
establish their own session identities. Git status and model loading time are
recorded separately and may vary. If compatibility fails, the runner stops
before appending a session or starting inference. Restore the recorded source
and runtime to resume a partial run. A started task without a terminal result
stops the run for manual investigation, as does a corrupt or truncated journal.
Remote inference and local persistence cannot guarantee exactly-once execution
across arbitrary failures. Preserve the journal as evidence if a request is
ambiguous. File locking coordinates processes sharing the same directory on a
filesystem that honors local locks. Independent copies represent independent
runs.

Qwen occupies execution indices 1?60. After auditing those 60 terminal
results, Gemini can run in the same directory at indices 61?120 using
`--provider Gemini` and a `GEMINI_API_KEY` environment variable. The entrypoint
checks Qwen completion before issuing Gemini requests. Dataset preflight and
explicit Qwen loading may fetch the pinned files if the runtime cache is empty.
