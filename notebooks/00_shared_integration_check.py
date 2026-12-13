# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "marimo==0.26.1",
#     "pydantic==2.14.1",
#     "google-genai==2.31.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md("""
    # Shared client integration check

    Set the repository root to the checkout or the extracted Molab snapshot.
    Gemini needs the Gemini SDK and a configured API key. Qwen needs the
    previously validated CUDA/BF16 environment with GPU packages available.
    Choose one provider and run its smoke test when ready.
    """)
    return (mo,)


@app.cell
def _(mo):
    from pathlib import Path

    _cwd = Path.cwd()
    _default_root = next(
        (str(path) for path in (_cwd, *_cwd.parents)
         if (path / "scripts/smoke_test_llm.py").is_file()),
        "",
    )
    repository_root = mo.ui.text(value=_default_root, label="Repository root", full_width=True)
    source_sha = mo.ui.text(label="Snapshot commit SHA (optional, 40 hex characters)")
    provider = mo.ui.dropdown(["gemini", "qwen"], label="Provider")
    run_integration = mo.ui.run_button(label="Run shared smoke test")
    mo.vstack([repository_root, source_sha, provider, run_integration])
    return Path, provider, repository_root, run_integration, source_sha


@app.cell
def _(Path, mo, provider, repository_root, run_integration, source_sha):
    import json
    import re
    import sys
    from datetime import UTC, datetime

    mo.stop(not run_integration.value)
    mo.stop(not provider.value, mo.md("Select Gemini or Qwen."))

    _root_text = repository_root.value.strip()
    mo.stop(not _root_text, mo.md("Enter the repository root."))
    _root = Path(_root_text).expanduser().resolve()
    _expected_modules = (_root / "src/llm/__init__.py", _root / "scripts/smoke_test_llm.py")
    mo.stop(
        not all(path.is_file() for path in _expected_modules),
        mo.md("The repository root must contain both src/llm and scripts/smoke_test_llm.py."),
    )
    _sha = source_sha.value.strip() or None
    mo.stop(
        _sha is not None and re.fullmatch(r"[0-9a-fA-F]{40}", _sha) is None,
        mo.md("Enter a full 40-character Git SHA, or leave it blank for a checkout."),
    )
    _sys_paths = [str(_root / "src"), str(_root)]
    sys.path[:0] = [path for path in _sys_paths if path not in sys.path]

    import llm
    from scripts import smoke_test_llm

    mo.stop(
        tuple(Path(module.__file__).resolve() for module in (llm, smoke_test_llm))
        != _expected_modules,
        mo.md("Python loaded source from a different root. Restart the kernel and try again."),
    )

    if provider.value == "gemini":
        _client = llm.GeminiClient()
        try:
            integration_report = smoke_test_llm.run_smoke_test(_client, source_sha=_sha)
        finally:
            _client.close()
    else:
        _client = llm.QwenClient().load()
        integration_report = smoke_test_llm.run_smoke_test(_client, source_sha=_sha)

    _stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    mo.vstack([
        mo.md(f"**{provider.value} smoke test summary**"),
        mo.ui.table([integration_report["summary"]]),
        mo.download(
            data=json.dumps(integration_report, ensure_ascii=False, indent=2).encode("utf-8"),
            filename=f"{provider.value}_shared_integration_{_stamp}.json",
            mimetype="application/json",
        ),
    ])
    return (integration_report,)


if __name__ == "__main__":
    app.run()
