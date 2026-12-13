# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["marimo", "datasets", "pandas", "scikit-learn", "pydantic", "google-genai==2.31.0", "python-dotenv"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _(mo):
    mo.md("""
    # Phase 1.6.1 — Dataset Loader & Evaluation Records

    Prepare ViWikiFC for Vietnamese fact verification (D-CCAR).
    The notebook loads the pinned revision, builds a train-only corpus, and
    separates claims from gold labels and evidence mappings. Record IDs are for
    joining results during evaluation. Only the claim belongs in a direct LLM prompt.

    Open this notebook from the repository root. On Molab, upload the repository
    source alongside the notebook. If the extracted repository is elsewhere,
    set `VIWIKIFC_REPO_ROOT` to its path before running.
    """)


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    import marimo as mo

    _start = Path(os.environ.get("VIWIKIFC_REPO_ROOT", Path.cwd())).resolve()
    _repo_root = next(
        (path for path in (_start, *_start.parents)
         if (path / "src/evaluation/dataset.py").is_file()),
        None,
    )
    if _repo_root is None:
        raise FileNotFoundError(
            "Upload src/evaluation/dataset.py and set VIWIKIFC_REPO_ROOT to the repository root."
        )
    _src = str(_repo_root / "src")
    if _src not in sys.path:
        sys.path.insert(0, _src)

    from evaluation import dataset as viwikifc

    ACTIVE_SPLIT = "dev"
    EXPECTED_SPLIT_SIZES = {"train": 16738, "dev": 2090, "test": 2091}
    EXPECTED_SOURCE_COUNTS = {"dev": 2088, "test": 2091}

    print("Dataset:", viwikifc.DATASET_ID)
    print("Revision:", viwikifc.DATASET_REVISION)
    print("Seed:", viwikifc.SEED)
    print("Active split:", ACTIVE_SPLIT)
    return (
        ACTIVE_SPLIT,
        EXPECTED_SOURCE_COUNTS,
        EXPECTED_SPLIT_SIZES,
        Path,
        mo,
        os,
        sys,
        viwikifc,
    )


@app.cell
def _(viwikifc):
    raw_dataset = viwikifc.load_viwikifc()
    print(raw_dataset)
    return (raw_dataset,)


@app.cell
def _(EXPECTED_SPLIT_SIZES, raw_dataset, viwikifc):
    records = viwikifc.prepare_records(raw_dataset)
    split_sizes = records.groupby("split", sort=False).size().to_dict()
    assert split_sizes == EXPECTED_SPLIT_SIZES, split_sizes
    assert records["record_id"].is_unique
    for _split, _count in split_sizes.items():
        assert records.loc[records["split"].eq(_split), "record_id"].tolist() == [
            f"{_split}:{position}" for position in range(_count)
        ]

    print("Official split sizes:", split_sizes)
    return records, split_sizes


@app.cell
def _(records, viwikifc):
    sentence_corpus = viwikifc.build_sentence_corpus(records)
    retrieval_documents = viwikifc.build_retrieval_documents(sentence_corpus)
    assert len(retrieval_documents) == 3812
    assert retrieval_documents["document_id"].is_unique
    assert retrieval_documents["text"].is_unique
    assert list(retrieval_documents.columns) == ["document_id", "text"]
    assert set(retrieval_documents["text"]) == set(
        records.loc[records["split"].eq("train"), "evidence"]
    )

    retrieval_documents.head()
    return retrieval_documents, sentence_corpus


@app.cell
def _(EXPECTED_SPLIT_SIZES, records, sentence_corpus, viwikifc):
    evaluation_manifest = viwikifc.build_evaluation_manifest(records, sentence_corpus)
    assert evaluation_manifest["record_id"].is_unique
    assert evaluation_manifest.groupby("split").size().to_dict() == {
        split: EXPECTED_SPLIT_SIZES[split] for split in ("dev", "test")
    }
    assert set(evaluation_manifest["source_document_id"].dropna()).issubset(
        sentence_corpus["document_id"]
    )

    print("Evaluation records:", len(evaluation_manifest))
    return (evaluation_manifest,)


@app.cell
def _(EXPECTED_SOURCE_COUNTS, evaluation_manifest, mo):
    availability_summary = (
        evaluation_manifest.assign(
            available=evaluation_manifest["source_document_id"].notna(),
        )
        .groupby("split")["available"]
        .agg(available="sum", total="count")
    )
    assert availability_summary["available"].to_dict() == EXPECTED_SOURCE_COUNTS

    mo.ui.table(availability_summary.reset_index())
    return (availability_summary,)


@app.cell
def _(ACTIVE_SPLIT, EXPECTED_SPLIT_SIZES, evaluation_manifest, viwikifc):
    inference_inputs, gold_records = viwikifc.split_evaluation_records(
        evaluation_manifest, split=ACTIVE_SPLIT,
    )
    assert list(inference_inputs.columns) == ["record_id", "claim"]
    assert list(gold_records.columns) == ["record_id", "verdict", "source_document_id"]
    assert len(inference_inputs) == len(gold_records) == EXPECTED_SPLIT_SIZES[ACTIVE_SPLIT]
    assert inference_inputs["record_id"].equals(gold_records["record_id"])

    inference_inputs.head()
    return gold_records, inference_inputs


@app.cell
def _(
    ACTIVE_SPLIT,
    availability_summary,
    evaluation_manifest,
    gold_records,
    inference_inputs,
    records,
    retrieval_documents,
    split_sizes,
    viwikifc,
):
    import json

    phase_1_6_1_summary = {
        "phase": "1.6.1",
        "dataset_id": viwikifc.DATASET_ID,
        "dataset_revision": viwikifc.DATASET_REVISION,
        "seed": viwikifc.SEED,
        "split_sizes": split_sizes,
        "total_records": len(records),
        "corpus_documents": len(retrieval_documents),
        "evaluation_records": len(evaluation_manifest),
        "source_availability": availability_summary.to_dict(orient="index"),
        "active_split": ACTIVE_SPLIT,
        "inference_records": len(inference_inputs),
        "gold_records": len(gold_records),
        "llm_calls": 0,
        "retrieval_calls": 0,
    }
    print(json.dumps(phase_1_6_1_summary, ensure_ascii=False, indent=2))
    return (json,)


@app.cell
def _(mo):
    mo.md("""
    # Phase 1.6.3 — B1 Direct LLM

    - Closed-book fact verification
    - Zero-shot prompting
    - No external evidence
    - No retrieval
    - Structured verdict prediction
    - Stratified dev pilot

    Set B1_PROVIDER to gemini or qwen before opening the notebook (default: qwen).
    """)


@app.cell
def _(Path, os, sys, viwikifc):
    import hashlib
    import platform
    import pandas as pd

    from datetime import UTC, datetime
    from time import perf_counter
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        confusion_matrix,
    )

    repository_root = (
        Path(viwikifc.__file__).resolve().parents[2]
    )

    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

    from llm import DirectVerificationResult, GeminiClient, QwenClient
    from verification import direct_llm
    from scripts import check_reproducibility as preflight

    METHOD_ID = "B1"
    PROVIDER = os.environ.get("B1_PROVIDER", "qwen")
    if PROVIDER not in ("gemini", "qwen"):
        raise ValueError("B1_PROVIDER must be gemini or qwen.")

    SAMPLES_PER_CLASS = 10
    PILOT_SEED = 42

    VERDICTS = (
        "SUPPORTED",
        "REFUTED",
        "NEI",
    )

    print("Method:", METHOD_ID)
    print("Provider:", PROVIDER)
    print("Planned claims:", SAMPLES_PER_CLASS * 3)
    return (
        DirectVerificationResult,
        GeminiClient,
        METHOD_ID,
        PILOT_SEED,
        PROVIDER,
        QwenClient,
        SAMPLES_PER_CLASS,
        UTC,
        VERDICTS,
        accuracy_score,
        confusion_matrix,
        datetime,
        direct_llm,
        f1_score,
        hashlib,
        pd,
        perf_counter,
        platform,
        preflight,
        repository_root,
    )


@app.cell
def _(gold_records, inference_inputs, preflight, raw_dataset, viwikifc):
    assert (
        preflight.loaded_cache_revision(
            raw_dataset.cache_files
        )
        == viwikifc.DATASET_REVISION
    )

    b1_dataset_fingerprints = {
        "dev_inference_inputs": preflight.fingerprint(
            inference_inputs,
            ("record_id", "claim"),
        ),

        "dev_gold_records": preflight.fingerprint(
            gold_records,
            ("record_id", "verdict", "source_document_id"),
        ),
    }

    assert b1_dataset_fingerprints == {
        "dev_inference_inputs":
            "103697b11a0d7f0bce5c2d1e779662e503e1139f4fc80a8008982e19c5bf3dbe",

        "dev_gold_records":
            "960d381283de67d7710028f82e5edc68027f1bc313796656f80e4e9827794c12",
    }

    assert len(inference_inputs) == 2090
    assert len(gold_records) == 2090

    b1_data_verified = True

    print("B1 dataset guard: PASS")
    return b1_data_verified, b1_dataset_fingerprints


@app.cell
def _(
    PILOT_SEED,
    SAMPLES_PER_CLASS,
    gold_records,
    hashlib,
    inference_inputs,
    preflight,
):
    def sampling_key(record_id: str, seed: int) -> str:
        return hashlib.sha256(
            f"{seed}:{record_id}".encode("utf-8")
        ).hexdigest()


    _selection = gold_records.assign(
        sample_key=gold_records["record_id"].map(
            lambda record_id: sampling_key(
                record_id,
                PILOT_SEED,
            )
        )
    )

    pilot_selection = (
        _selection
        .sort_values(["sample_key", "record_id"])
        .groupby("verdict", sort=False)
        .head(SAMPLES_PER_CLASS)
        .sort_values(["sample_key", "record_id"])
        .reset_index(drop=True)
    )

    pilot_inputs = (
        pilot_selection[["record_id"]]
        .merge(
            inference_inputs,
            on="record_id",
            how="left",
            validate="one_to_one",
        )
    )

    pilot_gold = pilot_selection[
        ["record_id", "verdict"]
    ].reset_index(drop=True)

    pilot_fingerprint = preflight.fingerprint(
        pilot_inputs,
        ("record_id", "claim"),
    )

    print("Pilot size:", len(pilot_inputs))
    print("Pilot SHA256:", pilot_fingerprint)

    pilot_gold["verdict"].value_counts()
    return pilot_fingerprint, pilot_gold, pilot_inputs


@app.cell
def _(SAMPLES_PER_CLASS, VERDICTS, b1_data_verified, pilot_fingerprint, pilot_gold, pilot_inputs):
    assert b1_data_verified
    assert pilot_fingerprint == "b597bd8e864056d61081aa94b43cbb72441d7a829dc2cb0e62c9db3436635586"

    assert len(pilot_inputs) == 30
    assert pilot_inputs["record_id"].is_unique
    assert pilot_inputs["claim"].notna().all()

    assert list(pilot_inputs.columns) == [
        "record_id",
        "claim",
    ]

    assert list(pilot_gold.columns) == [
        "record_id",
        "verdict",
    ]

    assert pilot_gold["verdict"].value_counts().to_dict() == {
        verdict: SAMPLES_PER_CLASS
        for verdict in VERDICTS
    }

    assert pilot_inputs["record_id"].equals(
        pilot_gold["record_id"]
    )

    b1_pilot_verified = True

    print("Pilot validation: PASS")
    print("Inference boundary: PASS")
    return (b1_pilot_verified,)


@app.cell
def _(direct_llm, mo):
    mo.md("### System prompt\n" + direct_llm.B1_SYSTEM_PROMPT)


@app.cell
def _(DirectVerificationResult):
    from pydantic import ValidationError

    _valid = DirectVerificationResult.model_validate_json(
        '{"verdict":"SUPPORTED","explanation":"Ví dụ."}',
        strict=True,
    )

    assert _valid.verdict == "SUPPORTED"

    _invalid_examples = [
        '{"verdict":"UNKNOWN","explanation":"Ví dụ."}',
        '{"verdict":"NEI"}',
        'This is not JSON',
        '{"verdict":1,"explanation":"Ví dụ."}',
    ]

    for _example in _invalid_examples:
        try:
            DirectVerificationResult.model_validate_json(
                _example,
                strict=True,
            )
        except ValidationError:
            pass
        else:
            raise AssertionError("Invalid output accepted")

    print("Direct schema sanity tests: PASS")


@app.cell
def _(PROVIDER, os, platform, preflight, repository_root):
    def capture_b1_session_metadata():
        from dotenv import load_dotenv

        load_dotenv()
        packages = {name: preflight.installed_version(name) for name in preflight.PACKAGES}
        assert packages["pydantic"] is not None
        assert packages["scikit-learn"] is not None
        gpu = None
        if PROVIDER == "gemini":
            assert packages["google-genai"] == "2.31.0"
            assert os.environ.get("GEMINI_API_KEY"), "Configure GEMINI_API_KEY before running."
        else:
            gpu = preflight.gpu_info(packages["torch"])
            assert gpu["cuda_available"]
            assert gpu["default_device_bf16_supported"]

        manual_sha = os.environ.get("VIWIKIFC_SOURCE_SHA", "").strip() or None
        if manual_sha is not None and not preflight.GIT_SHA.fullmatch(manual_sha):
            raise ValueError("VIWIKIFC_SOURCE_SHA must be a full Git SHA.")
        return {
            "source": preflight.source_info(repository_root, manual_sha),
            "environment": {
                "python": platform.python_version(),
                "os": platform.system(),
                "architecture": platform.machine(),
                "packages": packages,
                "gpu": gpu,
            },
        }

    return (capture_b1_session_metadata,)


@app.cell
def _(PROVIDER, mo):
    run_b1 = mo.ui.run_button(
        label=f"Run B1 — {PROVIDER} — 30 claims"
    )

    run_b1
    return (run_b1,)


@app.cell
def _(
    GeminiClient,
    METHOD_ID,
    PROVIDER,
    QwenClient,
    UTC,
    b1_pilot_verified,
    capture_b1_session_metadata,
    datetime,
    direct_llm,
    mo,
    perf_counter,
    pilot_inputs,
    run_b1,
):
    mo.stop(not run_b1.value)

    assert b1_pilot_verified

    _b1_started = datetime.now(UTC)
    b1_session = capture_b1_session_metadata()

    _client = (
        GeminiClient()
        if PROVIDER == "gemini"
        else QwenClient()
    )

    b1_model_configuration = _client.configuration()

    b1_load_seconds = None

    if PROVIDER == "qwen":
        _load_start = perf_counter()
        _client.load()

        b1_load_seconds = (
            perf_counter() - _load_start
        )

    b1_predictions = []
    b1_stop_reason = None

    _batch_start = perf_counter()

    try:
        for _row in pilot_inputs.itertuples(index=False):
            _result = direct_llm.predict_direct(
                _client,
                _row.claim,
            )

            _log = _result.to_dict()

            _prediction = (
                _result.parsed.verdict
                if _result.status == "ok"
                and _result.parsed is not None
                else None
            )

            b1_predictions.append({
                "record_id": _row.record_id,
                "method": METHOD_ID,
                "predicted_verdict": _prediction,
                **_log,
            })

            print(
                f"{len(b1_predictions)}/{len(pilot_inputs)}",
                _row.record_id,
                _result.status,
                _prediction,
            )

            if _result.status == "error":
                b1_stop_reason = {
                    "record_id": _row.record_id,
                    "error_type": _result.error_type,
                    "error_code": _result.error_code,
                }
                break

    finally:
        if PROVIDER == "gemini":
            _client.close()

    b1_batch_seconds = (
        perf_counter() - _batch_start
    )

    b1_generated_at = _b1_started.isoformat()

    print("Attempted claims:", len(b1_predictions))
    print("Stop reason:", b1_stop_reason)
    return (
        b1_batch_seconds,
        b1_generated_at,
        b1_load_seconds,
        b1_model_configuration,
        b1_predictions,
        b1_session,
        b1_stop_reason,
    )


@app.cell
def _(VERDICTS, b1_predictions, pd, pilot_gold):
    b1_prediction_df = pd.DataFrame(
        b1_predictions
    )

    assert b1_prediction_df["record_id"].is_unique

    assert set(
        b1_prediction_df["record_id"]
    ).issubset(
        set(pilot_gold["record_id"])
    )

    b1_evaluation = pilot_gold.merge(
        b1_prediction_df[
            [
                "record_id",
                "predicted_verdict",
                "status",
            ]
        ],
        on="record_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    b1_evaluation = b1_evaluation.assign(
        attempted=b1_evaluation["_merge"].eq("both"),

        valid=(
            b1_evaluation["status"].eq("ok")
            & b1_evaluation["predicted_verdict"].isin(
                VERDICTS
            )
        ),
    )

    assert len(b1_evaluation) == len(pilot_gold)

    b1_evaluation
    return b1_evaluation, b1_prediction_df


@app.cell
def _(
    VERDICTS,
    accuracy_score,
    b1_evaluation,
    b1_prediction_df,
    f1_score,
    pilot_gold,
):
    b1_valid_rows = b1_evaluation.loc[
        b1_evaluation["valid"]
    ]

    _n_planned = len(pilot_gold)
    _n_attempted = len(b1_prediction_df)
    _n_valid = len(b1_valid_rows)

    _n_correct = int(
        b1_valid_rows["verdict"].eq(
            b1_valid_rows["predicted_verdict"]
        ).sum()
    )

    b1_metrics = {
        "planned": _n_planned,
        "attempted": _n_attempted,
        "not_attempted": _n_planned - _n_attempted,

        "valid_predictions": _n_valid,
        "inference_failures": _n_attempted - _n_valid,

        "correct_predictions": _n_correct,

        "valid_output_rate": (
            _n_valid / _n_attempted
            if _n_attempted else None
        ),

        "completion_rate": (
            _n_attempted / _n_planned
        ),

        "valid_only_accuracy": (
            float(accuracy_score(
                b1_valid_rows["verdict"],
                b1_valid_rows["predicted_verdict"],
            ))
            if _n_valid else None
        ),

        "valid_only_macro_f1": (
            float(f1_score(
                b1_valid_rows["verdict"],
                b1_valid_rows["predicted_verdict"],
                labels=list(VERDICTS),
                average="macro",
                zero_division=0,
            ))
            if _n_valid else None
        ),

        "correct_over_planned": (
            _n_correct / _n_planned
        ),
    }

    b1_metrics
    return b1_metrics, b1_valid_rows


@app.cell
def _(VERDICTS, b1_valid_rows, confusion_matrix, pd):
    b1_confusion_matrix = confusion_matrix(
        b1_valid_rows["verdict"],
        b1_valid_rows["predicted_verdict"],
        labels=list(VERDICTS),
    )

    pd.DataFrame(
        b1_confusion_matrix,
        index=[
            f"Gold_{label}"
            for label in VERDICTS
        ],
        columns=[
            f"Pred_{label}"
            for label in VERDICTS
        ],
    )
    return (b1_confusion_matrix,)


@app.cell
def _(b1_evaluation, pilot_inputs):
    b1_wrong_examples = b1_evaluation.loc[
        b1_evaluation["valid"]
        & b1_evaluation["verdict"].ne(
            b1_evaluation["predicted_verdict"]
        )
    ].merge(
        pilot_inputs,
        on="record_id",
        validate="one_to_one",
    )

    b1_wrong_examples[
        [
            "record_id",
            "claim",
            "verdict",
            "predicted_verdict",
        ]
    ].head(5)


@app.cell
def _(b1_predictions):
    def summarize_usage(field: str) -> dict:
        values = [
            row[field]
            for row in b1_predictions
            if row.get(field) is not None
        ]

        return {
            "observed_count": len(values),
            "missing_count": (
                len(b1_predictions) - len(values)
            ),
            "total": sum(values) if values else None,
            "mean": (
                sum(values) / len(values)
                if values else None
            ),
        }


    b1_usage = {
        field: summarize_usage(field)
        for field in (
            "input_tokens",
            "output_tokens",
            "thinking_tokens",
            "total_tokens",
            "latency_seconds",
        )
    }

    b1_usage
    return (b1_usage,)


@app.cell
def _(
    METHOD_ID,
    PILOT_SEED,
    PROVIDER,
    SAMPLES_PER_CLASS,
    UTC,
    b1_batch_seconds,
    b1_confusion_matrix,
    b1_dataset_fingerprints,
    b1_generated_at,
    b1_load_seconds,
    b1_metrics,
    b1_model_configuration,
    b1_predictions,
    b1_session,
    b1_stop_reason,
    b1_usage,
    datetime,
    direct_llm,
    json,
    pilot_fingerprint,
    pilot_inputs,
    viwikifc,
):
    _b1_stamp = datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    b1_report_filename = (
        f"b1_{PROVIDER}_dev_{_b1_stamp}.json"
    )

    b1_predictions_filename = (
        f"b1_{PROVIDER}_predictions_{_b1_stamp}.jsonl"
    )

    b1_report = {
        "schema_version": 1,
        "phase": "1.6.3",
        "method": METHOD_ID,
        "provider": PROVIDER,

        "generated_at_utc": b1_generated_at,

        **b1_session,

        "dataset_id": viwikifc.DATASET_ID,
        "dataset_revision": viwikifc.DATASET_REVISION,
        "dataset_fingerprints": b1_dataset_fingerprints,

        "split": "dev",
        "sampling": {
            "strategy": "stratified_sha256",
            "seed": PILOT_SEED,
            "samples_per_class": SAMPLES_PER_CLASS,
            "fingerprint": pilot_fingerprint,
            "record_ids": pilot_inputs["record_id"].tolist(),
        },

        "prompt": direct_llm.prompt_metadata(),
        "prompt_sha256": direct_llm.prompt_fingerprint(),
        "model_configuration": b1_model_configuration,

        "retrieval_calls": 0,
        "inference_attempts": len(b1_predictions),
        "model_load_seconds": b1_load_seconds,
        "batch_seconds": b1_batch_seconds,
        "stop_reason": b1_stop_reason,

        "metrics": b1_metrics,
        "confusion_matrix": b1_confusion_matrix.tolist(),
        "usage": b1_usage,

        "predictions_file": b1_predictions_filename,
    }

    print(
        json.dumps(
            b1_report,
            indent=2,
            allow_nan=False,
        )
    )
    return b1_predictions_filename, b1_report, b1_report_filename


@app.cell
def _(
    b1_predictions,
    b1_predictions_filename,
    b1_report,
    b1_report_filename,
    json,
    mo,
):
    mo.vstack([
        mo.download(
            data=json.dumps(
                b1_report,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ).encode("utf-8"),

            filename=b1_report_filename,
            label="Download B1 experiment report",
        ),

        mo.download(
            data="".join(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
                for row in b1_predictions
            ).encode("utf-8"),

            filename=b1_predictions_filename,
            label="Download B1 predictions",
        ),
    ])


@app.cell
def _(PROVIDER, VERDICTS, b1_predictions, mo, pilot_inputs):
    mo.stop(PROVIDER != "gemini")

    b1_completed_ids = {
        row["record_id"]
        for row in b1_predictions
        if row["status"] == "ok"
        and row["predicted_verdict"] in VERDICTS
    }

    b1_pending_inputs = pilot_inputs.loc[
        ~pilot_inputs["record_id"].isin(
            b1_completed_ids
        )
    ].reset_index(drop=True)

    print("Completed in initial session:", len(b1_completed_ids))
    print("Pending after initial session:", len(b1_pending_inputs))

    b1_pending_inputs[["record_id"]]
    return b1_completed_ids, b1_pending_inputs


@app.cell
def _(b1_pending_inputs, mo):
    mo.stop(b1_pending_inputs.empty)
    run_b1_resume = mo.ui.run_button(
        label="Resume Gemini — remaining claims"
    )

    run_b1_resume
    return (run_b1_resume,)


@app.cell
def _(
    GeminiClient,
    METHOD_ID,
    UTC,
    b1_completed_ids,
    b1_model_configuration,
    b1_pending_inputs,
    capture_b1_session_metadata,
    datetime,
    direct_llm,
    mo,
    run_b1_resume,
):
    mo.stop(not run_b1_resume.value)

    import time as resume_time

    # Keep successful IDs for this initial run across explicit resume clicks.
    _pending = b1_pending_inputs.loc[~b1_pending_inputs["record_id"].isin(b1_completed_ids)]
    mo.stop(_pending.empty, mo.md("All pilot records already have a valid prediction."))
    b1_resume_planned_ids = _pending["record_id"].tolist()
    b1_resume_started_at = datetime.now(UTC).isoformat()
    b1_resume_session = capture_b1_session_metadata()
    _resume_client = GeminiClient()

    assert (
        _resume_client.configuration()
        == b1_model_configuration
    )

    b1_resume_predictions = []

    try:
        for _row in _pending.itertuples(
            index=False
        ):
            _result = direct_llm.predict_direct(
                _resume_client,
                _row.claim,
            )

            _prediction = (
                _result.parsed.verdict
                if _result.status == "ok"
                and _result.parsed is not None
                else None
            )

            b1_resume_predictions.append({
                "record_id": _row.record_id,
                "method": METHOD_ID,
                "predicted_verdict": _prediction,
                **_result.to_dict(),
            })

            print(
                _row.record_id,
                _result.status,
                _prediction,
            )

            if _result.status == "error":
                break

            if _prediction is not None:
                b1_completed_ids.add(_row.record_id)
            resume_time.sleep(5)

    finally:
        _resume_client.close()

    print(
        "Resume attempts:",
        len(b1_resume_predictions)
    )
    return b1_resume_planned_ids, b1_resume_predictions, b1_resume_session, b1_resume_started_at


@app.cell
def _(
    UTC,
    b1_model_configuration,
    b1_report,
    b1_report_filename,
    b1_resume_planned_ids,
    b1_resume_predictions,
    b1_resume_session,
    b1_resume_started_at,
    datetime,
    json,
    mo,
    pilot_fingerprint,
):
    b1_resume_report = {
        "phase": "1.6.3",
        "method": "B1",
        "provider": "gemini",
        "run_type": "resume",
        "started_at_utc": b1_resume_started_at,
        "previous_report": b1_report_filename,
        "pilot_fingerprint": pilot_fingerprint,
        "prompt_sha256": b1_report["prompt_sha256"],
        "model_configuration": b1_model_configuration,
        **b1_resume_session,
        "planned_record_ids": b1_resume_planned_ids,
        "attempted": len(b1_resume_predictions),
        "predictions": b1_resume_predictions,
    }

    _resume_stamp = datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    mo.download(
        data=json.dumps(
            b1_resume_report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ).encode("utf-8"),

        filename=f"b1_gemini_resume_{_resume_stamp}.json",
        label="Download Gemini resume report",
    )


if __name__ == "__main__":
    app.run()
