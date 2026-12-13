# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["marimo", "pandas", "numpy", "datasets", "huggingface-hub==2.7.0", "rank-bm25==0.2.2"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    mo.md("""
    # Phase 1.6.2 — BM25 retriever

    BM25 matches tokens in each dev claim to evidence texts drawn only from
    train. Source Evidence Hit@K measures whether the supplied source appears
    in the first K results. MRR@10 rewards higher ranks and assigns zero to
    a source missed at rank 10. K=5 is provisional for B2.

    Open from the repository root, or set VIWIKIFC_REPO_ROOT to the uploaded
    checkout on Molab. Run the full dev experiment using the button below.
    """)
    return mo, pd


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    _start = Path(os.environ.get("VIWIKIFC_REPO_ROOT", Path.cwd())).resolve()
    repository_root = next(
        (path for path in (_start, *_start.parents)
         if (path / "src/retrieval/bm25.py").is_file()
         and (path / "src/evaluation/dataset.py").is_file()
         and (path / "scripts/check_reproducibility.py").is_file()),
        None,
    )
    if repository_root is None:
        raise FileNotFoundError("Set VIWIKIFC_REPO_ROOT to the checkout containing src/ and scripts/.")
    _paths = [str(repository_root / "src"), str(repository_root)]
    sys.path[:0] = [path for path in _paths if path not in sys.path]

    from evaluation import dataset as viwikifc
    from evaluation import retrieval_metrics as metrics
    from retrieval import bm25
    from scripts import check_reproducibility as preflight

    for _module, _expected_path in (
        (viwikifc, "src/evaluation/dataset.py"),
        (metrics, "src/evaluation/retrieval_metrics.py"),
        (bm25, "src/retrieval/bm25.py"),
        (preflight, "scripts/check_reproducibility.py"),
    ):
        if Path(_module.__file__).resolve() != (repository_root / _expected_path).resolve():
            raise ImportError(f"Wrong source for {_module.__name__}. Check the root and restart the kernel.")

    packages = {name: preflight.installed_version(name) for name in preflight.PACKAGES}
    if packages["rank-bm25"] != "0.2.2":
        raise RuntimeError("The validated configuration requires rank-bm25==0.2.2.")
    manual_sha = os.environ.get("VIWIKIFC_SOURCE_SHA") or None
    if manual_sha and not preflight.GIT_SHA.fullmatch(manual_sha):
        raise ValueError("VIWIKIFC_SOURCE_SHA must be a full Git SHA.")
    return bm25, manual_sha, metrics, packages, preflight, repository_root, viwikifc


@app.cell
def _(preflight, viwikifc):
    _dataset = viwikifc.load_viwikifc()
    _revision = preflight.loaded_cache_revision(_dataset.cache_files)
    if _revision != viwikifc.DATASET_REVISION:
        raise ValueError(f"Expected ViWikiFC revision {viwikifc.DATASET_REVISION}, got {_revision!r}")
    _records = viwikifc.prepare_records(_dataset)
    _corpus = viwikifc.build_sentence_corpus(_records)
    retrieval_documents = viwikifc.build_retrieval_documents(_corpus)
    evaluation_manifest = viwikifc.build_evaluation_manifest(_records, _corpus)
    inference_inputs, gold_records = viwikifc.split_evaluation_records(evaluation_manifest, split="dev")
    return evaluation_manifest, gold_records, inference_inputs, retrieval_documents


@app.cell
def _(evaluation_manifest, gold_records, inference_inputs, preflight, retrieval_documents):
    # Reference digests confirmed in both saved Windows and Molab preflight reports.
    _expected = {
        "retrieval_documents": "70aa253fd0b10b6e58009f4e215e6f11c7d2255d679c86fbc2a2bbd6cff6ca90",
        "dev_inference_inputs": "103697b11a0d7f0bce5c2d1e779662e503e1139f4fc80a8008982e19c5bf3dbe",
        "dev_gold_records": "960d381283de67d7710028f82e5edc68027f1bc313796656f80e4e9827794c12",
        "test_manifest": "25feb6df97982c70d8a2a7cbe7abc67681112c4823bc3c8ba7b7e2af7d1dbc66",
    }
    _test = evaluation_manifest.loc[evaluation_manifest["split"].eq("test")]
    dataset_fingerprints = {
        "retrieval_documents": preflight.fingerprint(retrieval_documents, ("document_id", "text")),
        "dev_inference_inputs": preflight.fingerprint(inference_inputs, ("record_id", "claim")),
        "dev_gold_records": preflight.fingerprint(gold_records, ("record_id", "verdict", "source_document_id")),
        "test_manifest": preflight.fingerprint(
            _test, ("record_id", "split", "claim", "verdict", "source_document_id")
        ),
    }
    _mismatches = [key for key in _expected if dataset_fingerprints[key] != _expected[key]]
    if _mismatches:
        raise ValueError(f"Dataset fingerprint mismatch: {', '.join(_mismatches)}")
    print("Dataset fingerprints: 4/4 MATCH")
    return (dataset_fingerprints,)


@app.cell
def _(bm25, mo):
    _examples = ["Nguyễn Du là tác giả Truyện Kiều.", "VIỆT NAM có 54 dân tộc.", "Không sinh năm 1766."]
    mo.ui.table([{"text": text, "tokens": bm25.tokenize(text)} for text in _examples])


@app.cell
def _(bm25, dataset_fingerprints, retrieval_documents):
    from time import perf_counter

    if len(dataset_fingerprints) != 4:
        raise ValueError("All four dataset fingerprints are required before indexing.")
    _start = perf_counter()
    retriever = bm25.BM25Retriever(retrieval_documents)
    index_stats = {**retriever.index_stats(), "index_build_seconds": perf_counter() - _start}
    print(index_stats)
    return index_stats, perf_counter, retriever


@app.cell
def _(mo, retriever):
    mo.ui.table([retriever.inspect_token(token) for token in ("việt", "nam", "là", "không", "nguyễn", "kiều")])


@app.cell
def _(inference_inputs, mo, retriever):
    _claim = inference_inputs.iloc[0]["claim"]
    mo.vstack([mo.md(f"**First dev claim** — {_claim}"), mo.ui.table(retriever.retrieve(_claim, top_k=5))])


@app.cell
def _(mo):
    run_dev = mo.ui.run_button(label="Run BM25 on official dev")
    mo.vstack([run_dev])
    return (run_dev,)


@app.cell
def _(inference_inputs, metrics, mo, pd, perf_counter, retriever, run_dev):
    mo.stop(not run_dev.value)

    _start = perf_counter()
    prediction_rows = []
    for _row in inference_inputs.itertuples(index=False):
        _results = retriever.retrieve(_row.claim, top_k=metrics.MAX_K)
        prediction_rows.append({
            "record_id": _row.record_id,
            "retrieved_ids": [result["document_id"] for result in _results],
            "retrieved_scores": [result["score"] for result in _results],
        })
    batch_retrieval_seconds = perf_counter() - _start
    predictions = pd.DataFrame(prediction_rows)
    return batch_retrieval_seconds, prediction_rows, predictions


@app.cell
def _(gold_records, inference_inputs, metrics, mo, predictions):
    ranked_evaluation, retrieval_metrics = metrics.evaluate_retrieval(gold_records, predictions)
    _missed = ranked_evaluation["source_rank"].isna() | ranked_evaluation["source_rank"].gt(metrics.MAX_K)
    _misses = ranked_evaluation.loc[ranked_evaluation["source_available"] & _missed]
    available_misses = len(_misses)
    _examples = _misses.merge(inference_inputs, on="record_id", validate="one_to_one")
    mo.vstack([
        mo.md("**Source Evidence Hit@K and MRR@10**"),
        mo.ui.table(retrieval_metrics),
        mo.md(f"**Available sources missed at Top-10** — {available_misses}"),
        mo.ui.table(_examples[["record_id", "claim", "verdict", "source_document_id", "retrieved_ids"]].head(5)),
    ])
    return available_misses, retrieval_metrics


@app.cell
def _(
    available_misses, batch_retrieval_seconds, bm25, dataset_fingerprints, index_stats,
    inference_inputs, manual_sha, metrics, packages, pd, prediction_rows, preflight,
    repository_root, retrieval_metrics, retriever, viwikifc,
):
    import json
    import platform
    from datetime import UTC, datetime

    def _tokens_to_text(tokens):
        return json.dumps(list(tokens), ensure_ascii=False, separators=(",", ":"))

    _tokenized_docs = pd.DataFrame({
        "document_id": retriever.document_ids,
        "tokens": [_tokens_to_text(tokens) for tokens in retriever.tokenized_corpus],
    })
    _tokenized_queries = inference_inputs.assign(
        tokens=inference_inputs["claim"].map(lambda claim: _tokens_to_text(bm25.tokenize(claim)))
    )
    _now = datetime.now(UTC)
    _stamp = _now.strftime("%Y%m%dT%H%M%S%fZ")
    report_filename = f"bm25_dev_baseline_{_stamp}.json"
    predictions_filename = f"bm25_dev_predictions_{_stamp}.jsonl"
    bm25_report = {
        "schema_version": 1,
        "phase": "1.6.2",
        "method": "BM25Okapi",
        "generated_at_utc": _now.isoformat(),
        "source": preflight.source_info(repository_root, manual_sha),
        "dataset_id": viwikifc.DATASET_ID,
        "dataset_revision": viwikifc.DATASET_REVISION,
        "seed": viwikifc.SEED,
        "split": "dev",
        "fingerprint_format": "ordered-json-columns-rows-v1",
        "tokenized_fingerprint_format": "ordered-json-columns-rows-v1 with tokens as compact JSON array text",
        "dataset_fingerprints": dataset_fingerprints,
        "tokenized_fingerprints": {
            "corpus": preflight.fingerprint(_tokenized_docs, ("document_id", "tokens")),
            "queries": preflight.fingerprint(_tokenized_queries, ("record_id", "tokens")),
        },
        "configuration": {
            "tokenizer": "nfc_casefold_unicode_regex",
            "token_pattern": bm25.TOKEN_PATTERN,
            "corpus": "train_exact_evidence_text",
            "k1": bm25.K1, "b": bm25.B, "epsilon": bm25.EPSILON,
            "top_k_values": list(metrics.TOP_K_VALUES),
            "score_filter": "positive_only",
            "tie_breaking": "document_id_ascending",
            "provisional_b2_k": 5,
        },
        "environment": {"python": platform.python_version(), "os": platform.system(), "packages": packages},
        "index": index_stats,
        "num_queries": len(prediction_rows),
        "source_available": next(row["num_samples"] for row in retrieval_metrics if row["scope"] == "available_dev"),
        "empty_retrievals": sum(not row["retrieved_ids"] for row in prediction_rows),
        "available_source_misses_at_10": available_misses,
        "llm_calls": 0,
        "batch_retrieval_seconds": batch_retrieval_seconds,
        "metrics": retrieval_metrics,
        "predictions_file": predictions_filename,
    }
    # Serialize Python floats directly so score comparison uses full precision.
    report_json = json.dumps(bm25_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    predictions_jsonl = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in prediction_rows
    )
    return bm25_report, predictions_filename, predictions_jsonl, report_filename, report_json


@app.cell
def _(mo, predictions_filename, predictions_jsonl, report_filename, report_json):
    mo.vstack([
        mo.download(report_json.encode("utf-8"), filename=report_filename, label="Download BM25 report"),
        mo.download(predictions_jsonl.encode("utf-8"), filename=predictions_filename, label="Download dev predictions"),
    ])


if __name__ == "__main__":
    app.run()
