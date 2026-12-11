# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "accelerate==1.16.0",
#     "rank-bm25==0.2.2",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import sys as _sys

    _sys.path.insert(0, "/marimo")
    _sys.path.insert(0, "/marimo/src")

    from llm import GeminiClient, QwenClient
    from scripts.smoke_test_llm import run_smoke_test

    return GeminiClient, QwenClient, run_smoke_test


@app.cell
def _(GeminiClient, run_smoke_test):
    shared_gemini = GeminiClient()
    gemini_integration = run_smoke_test(shared_gemini)

    gemini_integration["summary"]
    return (gemini_integration,)


@app.cell
def _(QwenClient, run_smoke_test):
    shared_qwen = QwenClient().load()
    qwen_integration = run_smoke_test(shared_qwen)

    qwen_integration["summary"]
    return (qwen_integration,)


@app.cell
def _(gemini_integration, qwen_integration):
    import json as _json
    import marimo as _mo

    _mo.vstack([
        _mo.download(
            data=_json.dumps(
                gemini_integration,
                ensure_ascii=False,
                indent=2
            ).encode("utf-8"),
            filename="gemini_shared_integration.json"
        ),
        _mo.download(
            data=_json.dumps(
                qwen_integration,
                ensure_ascii=False,
                indent=2
            ).encode("utf-8"),
            filename="qwen_shared_integration.json"
        )
    ])


if __name__ == "__main__":
    app.run()
