# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "numpy", "pandas"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import platform
    import sys

    import marimo as mo
    import numpy as np
    import pandas as pd

    return mo, np, pd, platform, sys


@app.cell
def _(mo, pd, platform, sys, np):
    environment = {
        "Python": sys.version,
        "OS": platform.system(),
        "Architecture": platform.machine(),
        "Pandas": pd.__version__,
        "NumPy": np.__version__,
    }
    mo.ui.table(pd.DataFrame([environment]))
    return


@app.cell
def _(mo):
    mo.md(r"""
    # Vietnamese Fact Verification

    ## Research Environment Check

    Proposed method: D-CCAR

    Phase 1.4: Research Environment Setup
    """)
    return


@app.cell
def _(mo):
    run_experiment = mo.ui.run_button(label="Run Smoke Test")
    run_experiment
    return (run_experiment,)


@app.cell
def _(mo, np, run_experiment):
    mo.stop(not run_experiment.value)
    test_result = np.dot(np.array([1, 2]), np.array([2, 4]))
    mo.md(f"Smoke test result: **{test_result}**")
    return


if __name__ == "__main__":
    app.run()
