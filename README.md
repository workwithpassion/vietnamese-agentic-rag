# Vietnamese Agentic RAG

This project studies Dependency-Aware Claim Coverage-Guided Adaptive Retrieval
(D-CCAR) for Vietnamese multi-hop fact verification. The research aims to
evaluate whether tracking dependencies between subclaims and retrieving more
evidence when coverage is incomplete improves verification compared with
direct LLM, naive RAG, and iterative RAG baselines.

The local stack uses VS Code, Python 3.12, uv, and Marimo. The planned experiments
use Datasets, pandas, NumPy, rank-bm25, scikit-learn, matplotlib, Pydantic, and
python-dotenv. Development tools are pytest and Ruff.

## Repository structure

| Path | Purpose |
| --- | --- |
| `data/` | Raw data, processed data, and annotations |
| `notebooks/` | Environment check and planned research notebooks, including `05_d_ccar.py` |
| `src/` | Planned retrieval, verification, decomposition, agents, and evaluation code |
| `experiments/` | Experiment configurations, results, and local runtime logs |
| `docs/` | Literature, papers, and research report |
| `scripts/`, `tests/` | Environment checks, future helper scripts, and tests |

## Local setup and verification

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these
commands from the project root in the VS Code terminal:

```powershell
uv python install 3.12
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

## Molab plan and research status

The local environment and smoke-test notebook are ready. The next step for
[Molab](https://docs.marimo.io/guides/molab/) is to run the same notebook in a
cloud session and verify its package imports and smoke-test output.

Dataset preparation, baseline implementations, D-CCAR, and evaluation are
planned. No experiment results are available. The empty `.env.example` lists
the settings reserved for future LLM integration.
