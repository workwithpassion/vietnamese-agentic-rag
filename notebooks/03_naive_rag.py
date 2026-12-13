# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["marimo", "pandas", "numpy", "datasets", "huggingface-hub==2.7.0", "rank-bm25==0.2.2", "pydantic", "google-genai==2.31.0", "scikit-learn"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import json
    import platform
    from datetime import UTC, datetime

    import marimo as mo
    import pandas as pd

    mo.md("""
    # BM25 Retriever & B2 Naive RAG

    BM25 matches tokens in each dev claim to evidence texts drawn only from
    train. Source Evidence Hit@K measures whether the supplied source appears
    in the first K results. MRR@10 rewards higher ranks and assigns zero to
    a source missed at rank 10. B2 uses the first five retrieved documents.

    Open from the repository root, or set VIWIKIFC_REPO_ROOT to the uploaded
    checkout on Molab. All model calls require an explicit button click.

    ## 1. BM25 setup and dev retrieval
    """)
    return UTC, datetime, hashlib, json, mo, pd, platform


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
    UTC, available_misses, batch_retrieval_seconds, bm25, dataset_fingerprints, datetime,
    index_stats, inference_inputs, json, manual_sha, metrics, packages, pd, platform, prediction_rows, preflight,
    repository_root, retrieval_metrics, retriever, viwikifc,
):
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


@app.cell
def _(mo):
    mo.md("""
    ## 2. B2 prompt and single-claim demo

    The preview shows exactly what enters the prompt. Run the optional demo
    to compare the prediction and the source evidence rank.
    """)


@app.cell
def _(repository_root):
    import llm as b2_llm
    from verification import naive_rag
    import inspect as _inspect
    from pathlib import Path as _Path

    for _source, _relative_path in (
        (b2_llm, "src/llm/__init__.py"),
        (b2_llm.LLMClient, "src/llm/base.py"),
        (b2_llm.VerificationResult, "src/llm/schemas.py"),
        (b2_llm.GeminiClient, "src/llm/gemini_client.py"),
        (b2_llm.QwenClient, "src/llm/qwen_client.py"),
        (naive_rag, "src/verification/naive_rag.py"),
    ):
        if _Path(_inspect.getfile(_source)).resolve() != (repository_root / _relative_path).resolve():
            raise ImportError(f"Expected B2 source from {_relative_path}. Check the root and restart the kernel.")

    B2_TOP_K = naive_rag.B2_TOP_K
    b2_prompt_metadata = naive_rag.prompt_metadata()
    b2_prompt_fingerprint = naive_rag.prompt_fingerprint()
    b2_gemini_config = b2_llm.GeminiClient().configuration()
    b2_qwen_config = b2_llm.QwenClient().configuration()

    return (
        B2_TOP_K,
        b2_gemini_config,
        b2_llm,
        b2_prompt_fingerprint,
        b2_prompt_metadata,
        b2_qwen_config,
        naive_rag,
    )


@app.cell
def _(B2_TOP_K, inference_inputs, mo, naive_rag, retriever):
    b2_demo_inputs = inference_inputs.loc[inference_inputs["record_id"].eq("dev:1970")]
    _claim = b2_demo_inputs["claim"].item()
    b2_demo_retrieved = retriever.retrieve(query=_claim, top_k=B2_TOP_K)
    _prompt, _ = naive_rag.build_prompt_inputs(_claim, b2_demo_retrieved)
    mo.vstack([
        mo.md("**Prompt preview · dev:1970**"),
        mo.ui.table(b2_demo_retrieved),
        mo.plain_text(_prompt),
    ])
    return b2_demo_inputs, b2_demo_retrieved


@app.cell
def _(mo):
    b2_demo_provider = mo.ui.dropdown(
        options=["gemini", "qwen"], value="gemini", label="Demo backbone"
    )
    b2_run_demo = mo.ui.run_button(label="Run B2 single-claim demo")
    mo.vstack([b2_demo_provider, b2_run_demo])
    return b2_demo_provider, b2_run_demo


@app.cell
def _(b2_demo_inputs, b2_demo_provider, b2_run_demo, gold_records, mo, pd, run_b2_session):
    mo.stop(not b2_run_demo.value)
    _run = run_b2_session(b2_demo_provider.value, b2_demo_inputs)
    _attempt = _run["predictions"][0]
    _gold = gold_records.loc[gold_records["record_id"].eq(_attempt["record_id"])].iloc[0]
    _source_id = _gold["source_document_id"]
    _source_rank = next(
        (
            doc["rank"]
            for doc in (_attempt["retrieved_documents"] or [])
            if pd.notna(_source_id) and doc["document_id"] == _source_id
        ),
        None,
    )
    mo.json({
        "prediction": _attempt,
        "gold_verdict": _gold["verdict"],
        "verdict_match": (
            _attempt["predicted_verdict"] == _gold["verdict"]
            if _attempt["status"] == "ok" else None
        ),
        "source_available": bool(pd.notna(_source_id)),
        "source_document_id": _source_id if pd.notna(_source_id) else None,
        "source_rank": _source_rank,
        "source_hit_at_5": int(_source_rank is not None),
    })


@app.cell
def _(mo):
    mo.md("""
    ## 3. B2 pilot on 30 dev claims

    The pilot uses the same ordered claims as B1. Run this section only to
    start a new pilot. To continue a previous Gemini run, go to section 4.
    """)


@app.cell
def _(gold_records, hashlib, inference_inputs, preflight):

    B2_PILOT_SEED = 42
    B2_SAMPLES_PER_CLASS = 10

    # Reproduce the original B1 sampling procedure
    _b2_selection = gold_records.assign(
        sample_key=gold_records["record_id"].map(
            lambda record_id: hashlib.sha256(
                f"{B2_PILOT_SEED}:{record_id}".encode("utf-8")
            ).hexdigest()
        )
    )

    b2_pilot_selection = (
        _b2_selection
        .sort_values(["sample_key", "record_id"])
        .groupby("verdict", sort=False)
        .head(B2_SAMPLES_PER_CLASS)
        .sort_values(["sample_key", "record_id"])
        .reset_index(drop=True)
    )

    # Inference data
    b2_pilot_inputs = (
        b2_pilot_selection[["record_id"]]
        .merge(
            inference_inputs,
            on="record_id",
            how="left",
            validate="one_to_one"
        )
    )

    # Evaluation data
    b2_pilot_gold = b2_pilot_selection[
        ["record_id", "verdict", "source_document_id"]
    ].reset_index(drop=True)

    # Reuse existing fingerprint implementation
    b2_pilot_fingerprint = preflight.fingerprint(
        b2_pilot_inputs,
        ("record_id", "claim")
    )

    return b2_pilot_fingerprint, b2_pilot_gold, b2_pilot_inputs


@app.cell
def _(b2_pilot_fingerprint, b2_pilot_gold, b2_pilot_inputs):
    assert len(b2_pilot_inputs) == 30
    assert len(b2_pilot_gold) == 30

    assert b2_pilot_inputs["record_id"].is_unique
    assert b2_pilot_inputs["claim"].notna().all()

    assert list(b2_pilot_inputs.columns) == [
        "record_id",
        "claim"
    ]

    assert list(b2_pilot_gold.columns) == [
        "record_id",
        "verdict",
        "source_document_id"
    ]

    assert b2_pilot_gold["verdict"].value_counts().to_dict() == {
        "SUPPORTED": 10,
        "REFUTED": 10,
        "NEI": 10
    }

    assert b2_pilot_inputs["record_id"].equals(
        b2_pilot_gold["record_id"]
    )

    assert b2_pilot_fingerprint == (
        "b597bd8e864056d61081aa94b43cbb72441d7a829dc2cb0e62c9db3436635586"
    ), "B1/B2 pilot fingerprint mismatch"

    b2_pilot_verified = True

    return (b2_pilot_verified,)


@app.cell
def _(
    B2_TOP_K,
    b2_gemini_config,
    b2_llm,
    b2_pilot_fingerprint,
    b2_pilot_inputs,
    b2_pilot_verified,
    b2_prompt_fingerprint,
    b2_qwen_config,
    dataset_fingerprints,
    platform,
    preflight,
    retrieval_documents,
    retriever,
):

    B2_METHOD_ID = "B2"

    # 1. Pilot guard
    assert b2_pilot_verified
    assert len(b2_pilot_inputs) == 30

    assert len(retrieval_documents) == 3812
    assert len(dataset_fingerprints) == 4

    assert preflight.fingerprint(
        b2_pilot_inputs,
        ("record_id", "claim")
    ) == b2_pilot_fingerprint

    # 3. Prompt guard
    assert b2_prompt_fingerprint == (
        "3690fbba6230efd79aa98d1371ca96f638c3c0c138974b43f21b35f8b1b24330"
    )

    # 4. Retrieval guard
    assert B2_TOP_K == 5
    assert len(retriever.document_ids) == 3812

    # 5. Backbone guard
    assert (
        b2_llm.GeminiClient().configuration()
        == b2_gemini_config
    )

    assert (
        b2_llm.QwenClient().configuration()
        == b2_qwen_config
    )

    # 6. Environment
    b2_environment = {
        "python": platform.python_version(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "packages": {
            name: preflight.installed_version(name)
            for name in preflight.PACKAGES
        }
    }

    assert b2_environment["packages"]["rank-bm25"] == "0.2.2"
    assert b2_environment["packages"]["pydantic"] is not None

    # 7. Experiment configuration
    b2_experiment_config = {
        "method": B2_METHOD_ID,
        "split": "dev",
        "planned_samples": len(b2_pilot_inputs),
        "corpus_documents": len(retrieval_documents),
        "retriever": "BM25Okapi",
        "top_k": B2_TOP_K,
        "retrieval_calls_per_claim": 1,
        "max_inference_attempts_per_claim": 1,
        "query_rewriting": False,
        "claim_decomposition": False,
        "adaptive_retrieval": False,
        "automatic_retry": False,
        "empty_retrieval_policy": "call_llm_with_empty_context",
        "pilot_fingerprint": b2_pilot_fingerprint,
        "prompt_fingerprint": b2_prompt_fingerprint
    }

    b2_preflight_passed = True

    print("B2 pilot, prompt, retrieval and backbone guards passed.")
    return b2_experiment_config, b2_preflight_passed


@app.cell
def _(naive_rag):
    def run_b2_pilot(client, retriever, inputs, top_k=5):
        from time import perf_counter

        if list(inputs.columns) != ["record_id", "claim"]:
            raise ValueError("Invalid inference input fields")

        if not inputs["record_id"].is_unique:
            raise ValueError("Duplicate record IDs")

        predictions = []
        stop_reason = None

        batch_start = perf_counter()

        for row in inputs.itertuples(index=False):

            claim_start = perf_counter()

            try:
                retrieved, result = naive_rag.predict_naive_rag(client, retriever, row.claim, top_k=top_k)

            except Exception as exc:
                stop_reason = {
                    "record_id": row.record_id,
                    "stage": "pipeline",
                    "error_type": type(exc).__name__
                }

                predictions.append({
                    "record_id": row.record_id,
                    "method": "B2",
                    "status": "pipeline_error",
                    "predicted_verdict": None,
                    "error_type": type(exc).__name__,
                    "error_code": None,
                    "retrieved_documents": None,
                    "retrieval_calls": None,
                    "generation_calls": None,
                    "pipeline_seconds": perf_counter() - claim_start,
                })

                print(row.record_id, "pipeline_error")
                break

            pipeline_seconds = perf_counter() - claim_start

            predicted_verdict = (
                result.parsed.verdict
                if result.status == "ok"
                and result.parsed is not None
                else None
            )

            predictions.append({
                "record_id": row.record_id,
                "method": "B2",
                "predicted_verdict": predicted_verdict,

                "retrieved_documents": retrieved,
                "retrieved_ids": [doc["document_id"] for doc in retrieved],

                "retrieved_count": len(retrieved),

                "retrieval_calls": 1,
                "generation_calls": 1,

                "pipeline_seconds": pipeline_seconds,

                **result.to_dict()
            })

            print(f"{len(predictions)}/{len(inputs)}", row.record_id, result.status, predicted_verdict)

            if result.status == "error":
                stop_reason = {
                    "record_id": row.record_id,
                    "stage": "inference",
                    "error_type": result.error_type,
                    "error_code": result.error_code
                }

                break

        return {
            "predictions": predictions,
            "stop_reason": stop_reason,
            "batch_seconds": perf_counter() - batch_start,
        }


    return (run_b2_pilot,)


@app.cell
def _(
    B2_TOP_K, b2_demo_inputs, b2_demo_retrieved, b2_llm, b2_pilot_inputs,
    json, naive_rag, retriever, run_b2_pilot,
):
    class _MockClient(b2_llm.LLMClient):
        provider = "mock"

        def __init__(self, raw_response=None, provider_error=None):
            self.raw_response = raw_response
            self.provider_error = provider_error
            self.calls = 0
            self.last_prompt = None

        def configuration(self):
            return {"provider": self.provider}

        def _generate(self, user_prompt, system_prompt, schema):
            self.calls += 1
            self.last_prompt = user_prompt
            return b2_llm.InferenceResult(
                provider=self.provider,
                requested_model="mock",
                status="error" if self.provider_error is not None else "ok",
                raw_response=self.raw_response,
                error_type="RateLimitError" if self.provider_error == 429 else None,
                error_code=self.provider_error,
            )

    class _StubRetriever:
        def __init__(self, documents):
            self.documents = documents
            self.calls = 0

        def retrieve(self, query, top_k):
            self.calls += 1
            return self.documents[:top_k]

    class _FailingRetriever:
        def retrieve(self, query, top_k):
            raise RuntimeError("Mock retrieval failure")

    def _response(verdict, evidence_ids):
        return json.dumps({
            "verdict": verdict, "explanation": "Mock explanation.", "evidence_ids": evidence_ids
        })

    _claim = b2_demo_inputs["claim"].item()
    _nei = _response("NEI", [])
    _cases = [
        ([], _nei, None, "ok", None),
        ([], _response("SUPPORTED", []), None, "invalid_output", "missing_evidence_ids"),
        (b2_demo_retrieved, _response("SUPPORTED", ["UNKNOWN_ID"]), None, "invalid_output", "unknown_evidence_ids"),
        (b2_demo_retrieved, "{invalid json", None, "invalid_output", "invalid_json"),
        (b2_demo_retrieved, None, 429, "error", 429),
    ]
    for _documents, _raw, _provider_error, _status, _error_code in _cases:
        _client = _MockClient(_raw, _provider_error)
        _retriever = _StubRetriever(_documents)
        _, _result = naive_rag.predict_naive_rag(_client, _retriever, _claim, top_k=B2_TOP_K)
        assert (_result.status, _result.error_code) == (_status, _error_code)
        assert _client.calls == _retriever.calls == 1

    _client = _MockClient(_nei)
    _retrieved, _result = naive_rag.predict_naive_rag(_client, retriever, _claim, top_k=B2_TOP_K)
    assert _retrieved == b2_demo_retrieved
    assert _client.last_prompt == naive_rag.build_prompt_inputs(_claim, b2_demo_retrieved)[0]
    assert _result.status == "ok" and _result.parsed.verdict == "NEI"

    _client = _MockClient(_nei)
    _failed = run_b2_pilot(_client, _FailingRetriever(), b2_demo_inputs, top_k=B2_TOP_K)
    assert _failed["predictions"][0]["status"] == "pipeline_error"
    assert _client.calls == 0

    _client = _MockClient(_nei)
    _inputs = b2_pilot_inputs.head(2)
    _dry_run = run_b2_pilot(_client, retriever, _inputs, top_k=B2_TOP_K)
    _predictions = _dry_run["predictions"]
    assert _dry_run["stop_reason"] is None and _client.calls == 2
    assert [row["record_id"] for row in _predictions] == _inputs["record_id"].tolist()
    for _row in _predictions:
        assert _row["status"] == "ok"
        assert _row["retrieval_calls"] == _row["generation_calls"] == 1
        assert _row["retrieved_count"] <= B2_TOP_K and _row["pipeline_seconds"] >= 0

    b2_batch_dry_run_passed = True
    print("Offline B2 checks passed using mock responses.")
    return (b2_batch_dry_run_passed,)


@app.cell
def _(
    B2_TOP_K, UTC, b2_gemini_config, b2_llm, b2_qwen_config, datetime,
    manual_sha, perf_counter, platform, preflight, repository_root, retriever, run_b2_pilot,
):
    import os as _os

    def run_b2_session(provider, inputs):
        source = preflight.source_info(repository_root, manual_sha)
        packages = {name: preflight.installed_version(name) for name in preflight.PACKAGES}
        gpu = None
        if provider == "gemini":
            if packages["google-genai"] != "2.31.0":
                raise RuntimeError("This pilot requires google-genai==2.31.0.")
            if not _os.environ.get("GEMINI_API_KEY"):
                raise RuntimeError("Set GEMINI_API_KEY in the runtime before starting Gemini.")
            client = b2_llm.GeminiClient()
            expected_config = b2_gemini_config
        elif provider == "qwen":
            gpu = preflight.gpu_info(packages["torch"])
            if not gpu["cuda_available"] or not gpu["default_device_bf16_supported"]:
                raise RuntimeError("This Qwen configuration requires CUDA and BF16 support.")
            client = b2_llm.QwenClient()
            expected_config = b2_qwen_config
        else:
            raise ValueError(f"Unsupported provider: {provider}")

        model_load_seconds = None
        try:
            configuration = client.configuration()
            if configuration != expected_config:
                raise ValueError("Backbone configuration mismatch.")
            session = {
                "started_at_utc": datetime.now(UTC).isoformat(),
                "source": source,
                "environment": {
                    "python": platform.python_version(),
                    "os": platform.system(),
                    "architecture": platform.machine(),
                    "packages": packages,
                    "gpu": gpu,
                },
            }
            if provider == "qwen":
                started = perf_counter()
                client.load()
                model_load_seconds = perf_counter() - started
            batch = run_b2_pilot(client, retriever, inputs, top_k=B2_TOP_K)
        finally:
            if provider == "gemini":
                client.close()

        return {
            "model_configuration": configuration,
            "session": session,
            "model_load_seconds": model_load_seconds,
            "attempted": len(batch["predictions"]),
            **batch,
        }

    return (run_b2_session,)


@app.cell
def _(
    UTC, b2_experiment_config, b2_pilot_fingerprint, b2_pilot_inputs,
    b2_prompt_fingerprint, b2_prompt_metadata, dataset_fingerprints,
    datetime, json, mo, viwikifc,
):
    b2_report_fields = {
        "schema_version": 1,
        "phase": "1.6.4.4",
        "method": "B2",
        "dataset_id": viwikifc.DATASET_ID,
        "dataset_revision": viwikifc.DATASET_REVISION,
        "dataset_fingerprints": dataset_fingerprints,
        "pilot_record_ids": b2_pilot_inputs["record_id"].tolist(),
        "pilot_fingerprint": b2_pilot_fingerprint,
        "prompt": b2_prompt_metadata,
        "prompt_sha256": b2_prompt_fingerprint,
        "experiment_configuration": b2_experiment_config,
    }

    def b2_json_download(report, stem, label, started_at=None):
        when = datetime.fromisoformat(started_at) if started_at else datetime.now(UTC)
        stamp = when.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        return mo.download(
            data=payload.encode("utf-8"),
            filename=f"{stem}_{stamp}.json",
            mimetype="application/json",
            label=label,
        )

    def b2_is_valid_prediction(row):
        parsed = row.get("parsed")
        return (
            row.get("status") == "ok"
            and row.get("predicted_verdict") in ("SUPPORTED", "REFUTED", "NEI")
            and isinstance(parsed, dict)
            and parsed.get("verdict") == row["predicted_verdict"]
        )

    return b2_is_valid_prediction, b2_json_download, b2_report_fields


@app.cell
def _(mo):
    b2_pilot_provider = mo.ui.dropdown(
        options=["gemini", "qwen"], value="gemini", label="Pilot backbone"
    )
    b2_run_pilot = mo.ui.run_button(label="Start new B2 pilot")
    mo.vstack([b2_pilot_provider, b2_run_pilot])
    return b2_pilot_provider, b2_run_pilot


@app.cell
def _(
    b2_batch_dry_run_passed, b2_is_valid_prediction, b2_json_download,
    b2_pilot_inputs, b2_pilot_provider, b2_preflight_passed, b2_report_fields,
    b2_run_pilot, mo, run_b2_session,
):
    mo.stop(not b2_run_pilot.value)
    assert b2_preflight_passed and b2_batch_dry_run_passed
    _provider = b2_pilot_provider.value
    _run = run_b2_session(_provider, b2_pilot_inputs)
    _report = {
        **b2_report_fields,
        "provider": _provider,
        "run_type": "development_pilot",
        "planned": len(b2_pilot_inputs),
        **_run,
    }
    _valid = sum(b2_is_valid_prediction(row) for row in _run["predictions"])
    _state = "complete" if _valid == len(b2_pilot_inputs) else "partial"
    _stem = f"b2_gemini_initial_{_state}" if _provider == "gemini" else "b2_qwen_dev_raw"
    mo.vstack([
        mo.md(f"**{_valid}/{len(b2_pilot_inputs)} valid predictions**"),
        b2_json_download(
            _report, _stem, f"Download {_provider} initial JSON",
            _run["session"]["started_at_utc"],
        ),
    ])


@app.cell
def _(mo):
    mo.md("""
    ## 4. Gemini resume and JSON checkpoint

    Upload the initial Gemini pilot JSON and all previously downloaded resume
    JSONs below. Review the pending IDs, then click **Resume pending Gemini
    claims** if you want to call Gemini. Download each new resume JSON before
    closing Molab. The accumulated checkpoint is for review and preserves all
    attempts, including errors.
    """)


@app.cell
def _(mo):
    b2_initial_file = mo.ui.file(label="Gemini initial JSON", filetypes=[".json"])
    b2_resume_files = mo.ui.file(
        label="Previous Gemini resume JSONs (optional)", filetypes=[".json"], multiple=True
    )
    mo.vstack([b2_initial_file, b2_resume_files])
    return b2_initial_file, b2_resume_files


@app.cell
def _(b2_gemini_config, b2_is_valid_prediction, b2_report_fields, datetime, hashlib, json):

    def b2_report_id(report):
        canonical = json.dumps(
            report, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def validate_b2_gemini_report(report, run_type):
        if not isinstance(report, dict):
            raise ValueError("Expected a JSON object.")
        expected = {
            **b2_report_fields,
            "provider": "gemini",
            "run_type": run_type,
            "model_configuration": b2_gemini_config,
        }
        # Older resume JSONs lack several identity fields. Check every field they
        # provide as well as the required shared fingerprints and configurations.
        legacy_resume = run_type == "manual_resume" and "initial_report_sha256" not in report
        optional = {"dataset_id", "dataset_revision", "pilot_record_ids", "prompt"} if legacy_resume else set()
        for field, value in expected.items():
            if (field not in optional or field in report) and report.get(field) != value:
                raise ValueError(f"Report mismatch for {field}.")

        started = datetime.fromisoformat(report["session"]["started_at_utc"])
        if started.utcoffset() is None:
            raise ValueError("Session start time must include a UTC offset.")
        pilot_ids = b2_report_fields["pilot_record_ids"]
        planned_ids = pilot_ids if run_type == "development_pilot" else report["planned_record_ids"]
        if (
            not isinstance(planned_ids, list)
            or planned_ids != [record_id for record_id in pilot_ids if record_id in planned_ids]
        ):
            raise ValueError("Planned IDs must be unique and in pilot order.")
        if run_type == "development_pilot" and report.get("planned") != len(planned_ids):
            raise ValueError("Initial report pilot count does not match.")
        rows = report["predictions"]
        if not isinstance(rows, list) or report.get("attempted") != len(rows):
            raise ValueError("Attempt count does not match predictions.")
        if [row["record_id"] for row in rows] != planned_ids[:len(rows)]:
            raise ValueError("Prediction IDs must match the attempted prefix of planned IDs.")
        for row in rows:
            if row.get("method") != "B2" or row.get("provider", "gemini") != "gemini":
                raise ValueError("An attempt belongs to a different method or provider.")
            if row.get("status") == "ok" and not b2_is_valid_prediction(row):
                raise ValueError(f"Successful attempt is missing a valid verdict for {row['record_id']}.")
        return started

    def b2_gemini_history(initial_file, resume_files):
        initial_name, initial = initial_file
        initial_started = validate_b2_gemini_report(initial, "development_pilot")
        initial_id = b2_report_id(initial)
        sessions = {}
        for name, report in resume_files:
            started = validate_b2_gemini_report(report, "manual_resume")
            if started <= initial_started:
                raise ValueError(f"{name} began before or at the initial session start.")
            if "initial_report_sha256" in report:
                if report["initial_report_sha256"] != initial_id:
                    raise ValueError(f"{name} was exported for a different initial report.")
            elif report.get("previous_report") != initial_name:
                raise ValueError(f"{name} names a different initial file. Upload it under its original name.")
            if started in sessions and sessions[started][1] != report:
                raise ValueError(f"Conflicting reports for the session in {name}.")
            sessions.setdefault(started, (name, report))

        resumes = [sessions[started] for started in sorted(sessions)]
        attempts = list(initial["predictions"])
        for _, report in resumes:
            attempts.extend(report["predictions"])
        first_valid = {}
        for row in attempts:
            if b2_is_valid_prediction(row):
                first_valid.setdefault(row["record_id"], row)
        pending_ids = [
            record_id for record_id in b2_report_fields["pilot_record_ids"]
            if record_id not in first_valid
        ]
        return resumes, attempts, first_valid, pending_ids

    return b2_gemini_history, b2_report_id


@app.cell
def _(b2_gemini_history, b2_initial_file, b2_resume_files, json, mo):
    mo.stop(not b2_initial_file.value, mo.md("Upload the initial JSON to verify Gemini progress."))
    try:
        b2_uploaded_initial = (b2_initial_file.name(), json.loads(b2_initial_file.contents()))
        b2_uploaded_resumes = [
            (item.name, json.loads(item.contents)) for item in b2_resume_files.value
        ]
        b2_gemini_history(b2_uploaded_initial, b2_uploaded_resumes)
    except (ValueError, TypeError, KeyError, AttributeError) as _exc:
        mo.stop(True, mo.md(f"**Could not load Gemini reports.** {_exc}"))
    return b2_uploaded_initial, b2_uploaded_resumes


@app.cell
def _(mo):
    get_b2_resumes, set_b2_resumes = mo.state({})
    return get_b2_resumes, set_b2_resumes


@app.cell
def _(
    b2_gemini_history, b2_json_download, b2_report_fields, b2_report_id,
    b2_uploaded_initial, b2_uploaded_resumes, get_b2_resumes, mo,
):
    _initial_name, _initial = b2_uploaded_initial
    _initial_id = b2_report_id(_initial)
    _reports = b2_uploaded_resumes + get_b2_resumes().get(_initial_id, [])
    _resumes, _attempts, _valid, _pending = b2_gemini_history(b2_uploaded_initial, _reports)
    _completed = [rid for rid in b2_report_fields["pilot_record_ids"] if rid in _valid]
    _checkpoint = {
        **b2_report_fields,
        "provider": "gemini",
        "run_type": "accumulated_checkpoint",
        "model_configuration": _initial["model_configuration"],
        "initial_filename": _initial_name,
        "initial_report_sha256": _initial_id,
        "planned": len(b2_report_fields["pilot_record_ids"]),
        "completed": len(_completed),
        "pending": len(_pending),
        "total_attempts": len(_attempts),
        "completed_ids": _completed,
        "pending_ids": _pending,
        "valid_predictions": [_valid[rid] for rid in _completed],
        "initial_report": _initial,
        "resume_filenames": [name for name, _ in _resumes],
        "resume_reports": [report for _, report in _resumes],
        "all_attempts": _attempts,
    }
    mo.vstack([
        mo.md(f"**{len(_completed)} valid · {len(_pending)} pending · {len(_attempts)} attempts**"),
        mo.json({"pending_record_ids": _pending}),
        b2_json_download(_checkpoint, "b2_gemini_checkpoint", "Download Gemini checkpoint JSON"),
    ])


@app.cell
def _(b2_uploaded_initial, mo):
    b2_run_gemini_resume = mo.ui.run_button(
        label=f"Resume pending Gemini claims ({b2_uploaded_initial[0]})"
    )
    b2_run_gemini_resume
    return (b2_run_gemini_resume,)


@app.cell
def _(
    UTC, b2_batch_dry_run_passed, b2_gemini_history, b2_json_download, b2_pilot_inputs,
    b2_preflight_passed, b2_report_fields, b2_report_id, b2_run_gemini_resume,
    b2_uploaded_initial, b2_uploaded_resumes, datetime, get_b2_resumes, mo,
    run_b2_session, set_b2_resumes,
):
    mo.stop(not b2_run_gemini_resume.value)
    assert b2_preflight_passed and b2_batch_dry_run_passed
    _initial_name, _initial = b2_uploaded_initial
    _initial_id = b2_report_id(_initial)
    _state = get_b2_resumes()
    _local = _state.get(_initial_id, [])
    _, _, _, _pending_ids = b2_gemini_history(b2_uploaded_initial, b2_uploaded_resumes + _local)
    mo.stop(not _pending_ids, mo.md("All pilot claims already have a valid prediction."))
    _inputs = b2_pilot_inputs.loc[b2_pilot_inputs["record_id"].isin(_pending_ids)]
    _run = run_b2_session("gemini", _inputs)
    _report = {
        **b2_report_fields,
        "provider": "gemini",
        "run_type": "manual_resume",
        "previous_report": _initial_name,
        "initial_report_sha256": _initial_id,
        "planned_record_ids": _pending_ids,
        **_run,
    }
    _started = _run["session"]["started_at_utc"]
    _stamp = datetime.fromisoformat(_started).astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    _filename = f"b2_gemini_resume_{_stamp}.json"
    set_b2_resumes({**_state, _initial_id: [*_local, (_filename, _report)]})
    mo.vstack([
        mo.md(f"**{_run['attempted']}/{len(_inputs)} pending claims attempted**"),
        b2_json_download(_report, "b2_gemini_resume", "Download this Gemini resume JSON", _started),
    ])


@app.cell
def _(mo):
    b2_run_frozen_evaluation = mo.ui.run_button(label="Evaluate frozen B2 checkpoints")
    mo.vstack([
        mo.md("""
        ## 5. Offline evaluation

        Recompute the pilot results from the two checkpoints and the pinned dev
        gold. The inputs and reference report are in `experiments/results/b2/`.
        """),
        b2_run_frozen_evaluation,
    ])
    return (b2_run_frozen_evaluation,)


@app.cell
def _(
    b2_gemini_config, b2_gemini_history, b2_is_valid_prediction, b2_qwen_config,
    b2_report_fields, b2_report_id, b2_run_frozen_evaluation, json, mo, repository_root,
):
    mo.stop(not b2_run_frozen_evaluation.value)
    _folder = repository_root / "experiments/results/b2"
    b2_reference_filename = "b2_dev_pilot_evaluation_20261213T130312839572Z.json"
    _names = {
        "gemini": "b2_gemini_checkpoint_complete.json",
        "qwen": "b2_qwen_checkpoint_complete.json",
    }
    _missing = [name for name in (b2_reference_filename, *_names.values()) if not (_folder / name).is_file()]
    mo.stop(bool(_missing), mo.md("Missing B2 artifacts: " + ", ".join(_missing)))

    b2_frozen_reference = json.loads((_folder / b2_reference_filename).read_bytes())
    _checkpoints = {
        provider: json.loads((_folder / name).read_bytes())
        for provider, name in _names.items()
    }
    _configs = {"gemini": b2_gemini_config, "qwen": b2_qwen_config}
    for _kind, _report in (("evaluation", b2_frozen_reference), *_checkpoints.items()):
        for _field, _expected in b2_report_fields.items():
            if _report.get(_field) != _expected:
                raise ValueError(f"{_kind} artifact mismatch for {_field}.")
    if b2_frozen_reference["run_type"] != "development_pilot_evaluation":
        raise ValueError("Expected the frozen B2 development pilot evaluation.")

    _gemini = _checkpoints["gemini"]
    _qwen = _checkpoints["qwen"]
    if _gemini["run_type"] != "accumulated_checkpoint" or _qwen["run_type"] != "development_pilot":
        raise ValueError("Expected the accumulated Gemini checkpoint and the complete raw Qwen run.")
    _initial = _gemini["initial_report"]
    if b2_report_id(_initial) != _gemini["initial_report_sha256"]:
        raise ValueError("The embedded Gemini initial report has a different hash.")
    _resumes, _gemini_attempts, _gemini_valid, _pending = b2_gemini_history(
        (_gemini["initial_filename"], _initial),
        list(zip(_gemini["resume_filenames"], _gemini["resume_reports"], strict=True)),
    )
    _pilot_ids = b2_report_fields["pilot_record_ids"]
    if (
        _pending or _gemini["pending"] != 0
        or _gemini_attempts != _gemini["all_attempts"]
        or _gemini["total_attempts"] != len(_gemini_attempts)
        or _gemini["completed"] != len(_gemini_valid)
        or _gemini["completed_ids"] != _pilot_ids
        or [_gemini_valid[rid] for rid in _pilot_ids] != _gemini["valid_predictions"]
    ):
        raise ValueError("Gemini checkpoint disagrees with its session history.")
    _qwen_attempts = _qwen["predictions"]
    if (
        _qwen["planned"] != len(_pilot_ids)
        or _qwen["attempted"] != len(_qwen_attempts)
        or [row["record_id"] for row in _qwen_attempts] != _pilot_ids
        or not all(b2_is_valid_prediction(row) for row in _qwen_attempts)
    ):
        raise ValueError("Qwen predictions do not match the complete ordered pilot.")

    b2_evaluation_inputs = {}
    for _provider, _sessions, _attempts, _final in (
        ("gemini", [_initial, *[report for _, report in _resumes]], _gemini_attempts, _gemini_valid),
        ("qwen", [_qwen], _qwen_attempts, {row["record_id"]: row for row in _qwen_attempts}),
    ):
        _checkpoint = _checkpoints[_provider]
        _artifact = {"filename": _names[_provider], "canonical_sha256": b2_report_id(_checkpoint)}
        if _artifact != b2_frozen_reference["backbones"][_provider]["artifact"]:
            raise ValueError(f"{_provider} checkpoint does not match the frozen reference hash.")
        if _checkpoint["provider"] != _provider or any(
            value["model_configuration"] != _configs[_provider]
            for value in (_checkpoint, *_sessions)
        ):
            raise ValueError(f"{_provider} checkpoint or session configuration mismatch.")
        if any(row["provider"] != _provider or row["method"] != "B2" for row in _attempts):
            raise ValueError(f"Unexpected method or provider in {_provider} attempts.")
        b2_evaluation_inputs[_provider] = {
            "model_configuration": _checkpoint["model_configuration"],
            "artifact": _artifact,
            "sessions": [
                {**{key: session[key] for key in (
                    "run_type", "session", "attempted", "stop_reason", "batch_seconds",
                )}, "model_load_seconds": session.get("model_load_seconds")}
                for session in _sessions
            ],
            "attempts": _attempts,
            "final": _final,
        }
    return b2_evaluation_inputs, b2_frozen_reference, b2_reference_filename


@app.cell
def _(b2_evaluation_inputs, b2_pilot_gold, mo):
    from sklearn.metrics import classification_report, confusion_matrix

    b2_label_order = ["SUPPORTED", "REFUTED", "NEI"]
    _ids = b2_pilot_gold["record_id"].tolist()
    _truth = b2_pilot_gold["verdict"].tolist()
    b2_classification = {}
    for _provider, _run in b2_evaluation_inputs.items():
        _predicted = [_run["final"][rid]["predicted_verdict"] for rid in _ids]
        _report = classification_report(
            _truth, _predicted, labels=b2_label_order, output_dict=True, zero_division=0,
        )
        b2_classification[_provider] = {
            "samples": len(_ids),
            "correct": sum(a == b for a, b in zip(_truth, _predicted, strict=True)),
            "accuracy": _report["accuracy"],
            "macro_f1": _report["macro avg"]["f1-score"],
            "classification_report": _report,
            "confusion_matrix": confusion_matrix(_truth, _predicted, labels=b2_label_order).tolist(),
            "label_order": b2_label_order,
        }
    mo.vstack([
        mo.md("### Classification Evaluation"),
        mo.ui.table([
            {"backbone": provider, **{key: scores[key] for key in ("correct", "samples", "accuracy", "macro_f1")}}
            for provider, scores in b2_classification.items()
        ]),
    ])
    return b2_classification, b2_label_order


@app.cell
def _(B2_TOP_K, b2_evaluation_inputs, b2_label_order, b2_llm, b2_pilot_gold, mo, pd):
    from llm.schemas import EvidenceValidationError, validate_evidence_ids

    b2_retrieval = {}
    b2_record_diagnostics = {}
    for _provider, _run in b2_evaluation_inputs.items():
        _rows = []
        _valid_citations = 0
        for _gold in b2_pilot_gold.itertuples(index=False):
            _prediction = _run["final"][_gold.record_id]
            _ranked_ids = [doc["document_id"] for doc in _prediction["retrieved_documents"]]
            if _ranked_ids != _prediction["retrieved_ids"] or len(_ranked_ids) > B2_TOP_K:
                raise ValueError(f"Invalid recorded retrieval for {_gold.record_id}.")
            _parsed = b2_llm.VerificationResult.model_validate(_prediction["parsed"], strict=True)
            try:
                validate_evidence_ids(_parsed, _ranked_ids)
            except EvidenceValidationError:
                pass
            else:
                _valid_citations += 1
            _source = None if pd.isna(_gold.source_document_id) else _gold.source_document_id
            _rank = _ranked_ids.index(_source) + 1 if _source in _ranked_ids else None
            _rows.append({
                "record_id": _gold.record_id,
                "gold_verdict": _gold.verdict,
                "predicted_verdict": _parsed.verdict,
                "correct": _parsed.verdict == _gold.verdict,
                "source_document_id": _source,
                "source_rank": _rank,
                "source_hit_at_5": _rank is not None,
                "retrieved_ids": _ranked_ids,
                "cited_ids": _parsed.evidence_ids,
                "explanation": _parsed.explanation,
            })
        _hits = sum(row["source_hit_at_5"] for row in _rows)
        _available = sum(row["source_document_id"] is not None for row in _rows)
        _by_verdict = {}
        for _verdict in b2_label_order:
            _group = [row for row in _rows if row["gold_verdict"] == _verdict]
            _group_hits = sum(row["source_hit_at_5"] for row in _group)
            _by_verdict[_verdict] = {"samples": len(_group), "hits": _group_hits, "hit_at_5": _group_hits / len(_group)}
        b2_record_diagnostics[_provider] = _rows
        b2_retrieval[_provider] = {
            "samples": len(_rows),
            "source_available": _available,
            "source_hits_at_5": _hits,
            "source_hit_at_5_all": _hits / len(_rows),
            "source_hit_at_5_available": _hits / _available if _available else None,
            "mean_retrieved_documents": sum(len(row["retrieved_ids"]) for row in _rows) / len(_rows),
            "citation_valid_count": _valid_citations,
            "citation_valid_rate": _valid_citations / len(_rows),
            "total_cited_ids": sum(len(row["cited_ids"]) for row in _rows),
            "source_hit_by_gold_verdict": _by_verdict,
        }
    mo.vstack([
        mo.md("### Retrieval Evaluation"),
        mo.ui.table([
            {"backbone": provider, **{key: scores[key] for key in ("samples", "source_hits_at_5", "citation_valid_count")}}
            for provider, scores in b2_retrieval.items()
        ]),
    ])
    return b2_record_diagnostics, b2_retrieval


@app.cell
def _(b2_evaluation_inputs, b2_is_valid_prediction, b2_pilot_gold, mo):
    _gold = dict(zip(b2_pilot_gold["record_id"], b2_pilot_gold["verdict"], strict=True))
    b2_resources = {}
    for _provider, _run in b2_evaluation_inputs.items():
        _attempts = _run["attempts"]
        _first = {}
        for _row in _attempts:
            _first.setdefault(_row["record_id"], _row)
        _first_valid = sum(b2_is_valid_prediction(row) for row in _first.values())
        _first_correct = sum(
            b2_is_valid_prediction(row) and row["predicted_verdict"] == _gold[rid]
            for rid, row in _first.items()
        )
        _resources = {
            "planned": len(_gold),
            "unique_attempted": len(_first),
            "total_attempts": len(_attempts),
            "sessions": len(_run["sessions"]),
            "first_attempt_success_count": _first_valid,
            "first_attempt_success_rate": _first_valid / len(_gold),
            "final_valid_predictions": len(_run["final"]),
            "failed_attempts": sum(not b2_is_valid_prediction(row) for row in _attempts),
            "sum_batch_seconds": sum(session["batch_seconds"] for session in _run["sessions"]),
            "first_attempt_correct": _first_correct,
            "first_attempt_accuracy_all": _first_correct / len(_gold),
        }
        for _field in (
            "retrieval_calls", "generation_calls", "input_tokens", "output_tokens",
            "total_tokens", "latency_seconds", "pipeline_seconds",
        ):
            _recorded = [row[_field] for row in _attempts if row.get(_field) is not None]
            _valid_values = [
                row[_field] for row in _run["final"].values() if row.get(_field) is not None
            ]
            _resources[_field] = {
                "recorded_total": sum(_recorded) if _recorded else None,
                "missing_attempts": len(_attempts) - len(_recorded),
                "mean_per_valid_prediction": sum(_valid_values) / len(_valid_values) if _valid_values else None,
            }
        b2_resources[_provider] = _resources
    mo.vstack([
        mo.md("### Resource and Reliability Evaluation"),
        mo.ui.table([
            {"backbone": provider, "attempts": score["total_attempts"], "failures": score["failed_attempts"],
             "first_attempt_accuracy": score["first_attempt_accuracy_all"], "recorded_tokens": score["total_tokens"]["recorded_total"]}
            for provider, score in b2_resources.items()
        ]),
    ])
    return (b2_resources,)


@app.cell
def _(
    B2_TOP_K, UTC, b2_classification, b2_evaluation_inputs, b2_frozen_reference,
    b2_json_download, b2_record_diagnostics, b2_reference_filename, b2_report_fields,
    b2_report_id, b2_resources, b2_retrieval, bm25, datetime, mo,
):
    from math import isclose

    def _compare(actual, expected, field):
        if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
            for key in actual:
                _compare(actual[key], expected[key], f"{field}.{key}")
        elif isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
            for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
                _compare(left, right, f"{field}[{index}]")
        elif isinstance(actual, float) and isinstance(expected, (int, float)):
            if not isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Frozen evaluation mismatch at {field}.")
        elif actual != expected:
            raise ValueError(f"Frozen evaluation mismatch at {field}.")

    _planned = len(b2_report_fields["pilot_record_ids"])
    _reproduced = {
        **b2_report_fields,
        "run_type": "development_pilot_evaluation",
        "retrieval_configuration": {
            "retriever": "BM25Okapi", "k1": bm25.K1, "b": bm25.B, "epsilon": bm25.EPSILON,
            "token_pattern": bm25.TOKEN_PATTERN, "top_k": B2_TOP_K, "corpus": "train_only",
            "score_filter": "positive_only", "tie_breaking": "document_id_ascending",
        },
        "evaluation_policy": {
            "planned_samples_per_backbone": _planned,
            "classification_scope": "final_valid_predictions",
            "recovery_selection": "first_valid_prediction",
            "first_attempt_accuracy_denominator": _planned,
            "failed_attempt_is_nei": False,
            "missing_token_usage_is_zero": False,
            "source_hit_is_semantic_sufficiency": False,
        },
        "backbones": {
            provider: {
                "model_configuration": run["model_configuration"],
                "artifact": run["artifact"],
                "sessions": run["sessions"],
                "classification": b2_classification[provider],
                "retrieval": b2_retrieval[provider],
                "resources": b2_resources[provider],
                "record_diagnostics": b2_record_diagnostics[provider],
            }
            for provider, run in b2_evaluation_inputs.items()
        },
    }
    for _field, _value in _reproduced.items():
        _compare(_value, b2_frozen_reference[_field], _field)

    b2_reproduced_report = {
        **_reproduced,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "limitations": b2_frozen_reference["limitations"],
        "reproduction": {
            "reference_filename": b2_reference_filename,
            "reference_canonical_sha256": b2_report_id(b2_frozen_reference),
            "matched": True,
            "float_relative_tolerance": 1e-12,
            "float_absolute_tolerance": 1e-12,
            "new_llm_calls": 0,
        },
    }
    mo.vstack([
        mo.md("### Combined Experiment Report\n\nRecomputed metrics match the frozen report."),
        b2_json_download(b2_reproduced_report, "b2_dev_pilot_reproduced", "Download reproduced evaluation JSON"),
    ])
    return (b2_reproduced_report,)


if __name__ == "__main__":
    app.run()
