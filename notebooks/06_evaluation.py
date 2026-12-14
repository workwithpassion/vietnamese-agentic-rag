# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "datasets",
#     "marimo>=0.26.1",
#     "pandas",
#     "scikit-learn",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _(classification_metrics):
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )

    labels = list(classification_metrics.LABEL_ORDER)

    y_true = (
        ["SUPPORTED"] * 10
        + ["REFUTED"] * 10
        + ["NEI"] * 10
    )

    y_pred = (
        ["SUPPORTED"] * 10
        + ["REFUTED"] * 8
        + ["NEI"] * 2
        + ["SUPPORTED"] * 4
        + ["REFUTED"] * 2
        + ["NEI"] * 4
    )

    print("Accuracy:", accuracy_score(y_true, y_pred))

    print(
        "Macro-F1:",
        f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        )
    )
    return (labels,)


@app.cell
def _():
    import pandas as pd

    demo_gold = pd.DataFrame([
        {"record_id": "A", "verdict": "SUPPORTED"},
        {"record_id": "B", "verdict": "REFUTED"},
        {"record_id": "C", "verdict": "NEI"},
        {"record_id": "D", "verdict": "SUPPORTED"},
        {"record_id": "E", "verdict": "REFUTED"},
    ])

    demo_predictions = pd.DataFrame([
        {
            "record_id": "C",
            "predicted_verdict": "NEI",
            "status": "ok",
        },
        {
            "record_id": "A",
            "predicted_verdict": "SUPPORTED",
            "status": "ok",
        },
        {
            "record_id": "E",
            "predicted_verdict": None,
            "status": "error",
        },
        {
            "record_id": "B",
            "predicted_verdict": "REFUTED",
            "status": "ok",
        },
    ])

    demo_aligned = demo_gold.merge(
        demo_predictions,
        on="record_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    print(demo_aligned.to_string(index=False))
    return demo_aligned, demo_gold, demo_predictions, pd


@app.cell
def _(demo_aligned, labels):
    demo_scored = demo_aligned.copy()

    demo_scored["attempted"] = (
        demo_scored["_merge"] == "both"
    )

    demo_scored["valid"] = (
        demo_scored["attempted"]
        & demo_scored["status"].eq("ok")
        & demo_scored["predicted_verdict"].isin(labels)
    )

    demo_scored["correct"] = (
        demo_scored["valid"]
        & demo_scored["verdict"].eq(
            demo_scored["predicted_verdict"]
        )
    )

    print(demo_scored[
        [
            "record_id",
            "attempted",
            "valid",
            "correct",
        ]
    ].to_string(index=False))


@app.cell
def _(demo_predictions, pd):
    demo_attempts = pd.concat(
        [
            demo_predictions,
            pd.DataFrame([
                {
                    "record_id": "E",
                    "predicted_verdict": "SUPPORTED",
                    "status": "ok",
                },
                {
                    "record_id": "E",
                    "predicted_verdict": "REFUTED",
                    "status": "ok",
                },
            ]),
        ],
        ignore_index=True,
    )

    demo_attempts["attempt_index"] = range(
        1, len(demo_attempts) + 1
    )

    print(demo_attempts.to_string(index=False))
    return (demo_attempts,)


@app.cell
def _(classification_metrics, demo_attempts):
    # E's first successful prediction wins even though a later one matches gold.
    selected_attempts = classification_metrics.select_first_valid(demo_attempts)
    print(selected_attempts.to_string(index=False))
    return (selected_attempts,)


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    _start = Path(os.environ.get("VIWIKIFC_REPO_ROOT", Path.cwd())).resolve()
    _expected_paths = (
        "src/evaluation/classification_metrics.py",
        "src/evaluation/dataset.py",
        "scripts/check_reproducibility.py",
    )
    evaluation_root = next(
        (path for path in (_start, *_start.parents)
         if all((path / relative).is_file() for relative in _expected_paths)),
        None,
    )
    if evaluation_root is None:
        raise FileNotFoundError("Set VIWIKIFC_REPO_ROOT to the evaluation checkout.")

    _paths = [str(evaluation_root / "src"), str(evaluation_root)]
    sys.path[:0] = [path for path in _paths if path not in sys.path]

    from evaluation import classification_metrics
    from evaluation import dataset as eval_dataset
    from scripts import check_reproducibility as eval_preflight

    for _module, _relative in zip(
        (classification_metrics, eval_dataset, eval_preflight), _expected_paths, strict=True
    ):
        if Path(_module.__file__).resolve() != (evaluation_root / _relative).resolve():
            raise ImportError(f"Wrong source for {_module.__name__}. Check the root and restart the kernel.")

    return classification_metrics, eval_dataset, eval_preflight, evaluation_root


@app.cell
def _(classification_metrics, demo_gold, selected_attempts):
    demo_evaluation_rows, demo_metrics = (
        classification_metrics.evaluate_classification(
            gold=demo_gold,
            selected=selected_attempts,
        )
    )

    print(
        demo_evaluation_rows[
            [
                "record_id",
                "verdict",
                "predicted_verdict",
                "attempted",
                "valid",
                "correct",
            ]
        ].to_string(index=False)
    )

    print("\nClassification Metrics:")

    for metric_name, metric_value in demo_metrics.items():
        print(f"{metric_name}: {metric_value}")


@app.cell
def _(evaluation_root):
    import hashlib
    import json

    _results = evaluation_root / "experiments/results"

    def _read(relative_path):
        return json.loads((_results / relative_path).read_text(encoding="utf-8"))

    history_b1_gemini = _read("b1/gemini/b1_gemini_consolidated_historical.json")
    history_b1_qwen = _read("b1/qwen/b1_qwen_dev_20261213T085335345309Z.json")
    _b2_checkpoints = {
        "gemini": "b2_gemini_checkpoint_complete.json",
        "qwen": "b2_qwen_checkpoint_complete.json",
    }
    history_b2_gemini = _read("b2/" + _b2_checkpoints["gemini"])
    history_b2_qwen = _read("b2/" + _b2_checkpoints["qwen"])
    history_b2_reference = _read("b2/b2_dev_pilot_evaluation_20261213T130312839572Z.json")

    assert history_b1_gemini["report_kind"] == "historical_b1_gemini_consolidation"
    assert history_b1_gemini["model_configuration"]["provider"] == "gemini"
    assert history_b1_qwen["method"] == "B1" and history_b1_qwen["provider"] == "qwen"
    assert history_b1_gemini["split"] == history_b1_qwen["split"] == "dev"
    _qwen_jsonl = "b1_qwen_predictions_20261213T085335345309Z.jsonl"
    assert history_b1_qwen["predictions_file"] == _qwen_jsonl
    assert history_b2_reference["method"] == "B2"
    assert history_b2_reference["run_type"] == "development_pilot_evaluation"
    assert history_b2_gemini["run_type"] == "accumulated_checkpoint"
    assert history_b2_qwen["run_type"] == "development_pilot"

    for _provider, _checkpoint in (("gemini", history_b2_gemini), ("qwen", history_b2_qwen)):
        assert _checkpoint["method"] == "B2" and _checkpoint["provider"] == _provider
        _artifact = history_b2_reference["backbones"][_provider]["artifact"]
        _canonical = json.dumps(_checkpoint, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        assert _artifact["filename"] == _b2_checkpoints[_provider]
        assert _artifact["canonical_sha256"] == hashlib.sha256(_canonical.encode("utf-8")).hexdigest()

    _gemini_attempts = history_b1_gemini["attempts"]
    assert [(_row["session"], _row["attempt_in_session"]) for _row in _gemini_attempts] == [
        (_session, _index)
        for _session, _count in (("initial", 16), ("resume", 15))
        for _index in range(1, _count + 1)
    ]

    # The artifacts store attempts in chronological order (sessions in resume order).
    historical_attempts = {
        "B1_Gemini": [row["prediction"] for row in _gemini_attempts],
        "B1_Qwen": [
            json.loads(line)
            for line in (_results / "b1/qwen" / _qwen_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ],
        "B2_Gemini": history_b2_gemini["all_attempts"],
        "B2_Qwen": history_b2_qwen["predictions"],
    }
    for _name, _rows in historical_attempts.items():
        _method, _provider = _name.split("_")
        assert all(row["method"] == _method and row["provider"] == _provider.lower() for row in _rows)
        print(_name, len(_rows))

    return (
        historical_attempts, history_b1_gemini, history_b1_qwen, history_b2_gemini,
        history_b2_qwen, history_b2_reference,
    )


@app.cell
def _(
    eval_dataset,
    eval_preflight,
    history_b1_gemini,
    history_b1_qwen,
    history_b2_gemini,
    history_b2_qwen,
    history_b2_reference,
):
    from hashlib import sha256

    history_dataset = eval_dataset.load_viwikifc()
    assert eval_preflight.loaded_cache_revision(history_dataset.cache_files) == eval_dataset.DATASET_REVISION

    _records = eval_dataset.prepare_records(history_dataset)
    _corpus = eval_dataset.build_sentence_corpus(_records)
    _manifest = eval_dataset.build_evaluation_manifest(_records, _corpus)
    _inference, _gold = eval_dataset.split_evaluation_records(_manifest, split="dev")

    _b1_fingerprints = {
        "dev_gold_records": eval_preflight.fingerprint(_gold, ("record_id", "verdict", "source_document_id")),
        "dev_inference_inputs": eval_preflight.fingerprint(_inference, ("record_id", "claim")),
    }
    _b2_fingerprints = {
        **_b1_fingerprints,
        "retrieval_documents": eval_preflight.fingerprint(
            eval_dataset.build_retrieval_documents(_corpus), ("document_id", "text"),
        ),
        "test_manifest": eval_preflight.fingerprint(
            _manifest.loc[_manifest["split"].eq("test")],
            ("record_id", "split", "claim", "verdict", "source_document_id"),
        ),
    }

    # Replay the frozen stratified SHA256 sampling from the pinned dataset.
    _ranked = _gold.assign(
        sample_key=_gold["record_id"].map(
            lambda record_id: sha256(f"42:{record_id}".encode()).hexdigest()
        )
    ).sort_values(["sample_key", "record_id"])
    _pilot_ids = _ranked.groupby("verdict", sort=False).head(10)["record_id"].tolist()
    history_pilot_gold = _gold.set_index("record_id").loc[_pilot_ids].reset_index()
    _pilot_inputs = _inference.set_index("record_id").loc[_pilot_ids].reset_index()
    assert len(history_pilot_gold) == 30 and history_pilot_gold["record_id"].is_unique
    _pilot_hash = eval_preflight.fingerprint(_pilot_inputs, ("record_id", "claim"))
    assert _pilot_hash == "b597bd8e864056d61081aa94b43cbb72441d7a829dc2cb0e62c9db3436635586"

    for _report in (history_b1_gemini, history_b1_qwen, history_b2_gemini, history_b2_qwen, history_b2_reference):
        assert _report["dataset_id"] == eval_dataset.DATASET_ID
        assert _report["dataset_revision"] == eval_dataset.DATASET_REVISION
        if "sampling" in _report:
            assert _report["dataset_fingerprints"] == _b1_fingerprints
            assert _report["sampling"]["record_ids"] == _pilot_ids
            assert _report["sampling"]["fingerprint"] == _pilot_hash
        else:
            assert _report["dataset_fingerprints"] == _b2_fingerprints
            assert _report["pilot_record_ids"] == _pilot_ids
            assert _report["pilot_fingerprint"] == _pilot_hash

    print("Pinned dataset revision, fingerprints, and ordered pilot IDs: MATCH")
    print(history_pilot_gold["verdict"].value_counts())
    return (history_pilot_gold,)


@app.cell
def _(classification_metrics, historical_attempts, pd):
    def normalize_history(raw_attempts):
        rows = []
        for attempt_index, row in enumerate(raw_attempts, start=1):
            parsed = row.get("parsed")
            predicted = row.get("predicted_verdict")
            # Historical format check. The shared evaluator receives normalized rows.
            if row["status"] == "ok" and (not isinstance(parsed, dict) or parsed.get("verdict") != predicted):
                raise ValueError(f"Inconsistent historical parsed verdict for {row['record_id']}")

            rows.append({
                "record_id": row["record_id"],
                "predicted_verdict": predicted,
                "status": row["status"],
                "attempt_index": attempt_index,
            })
        return pd.DataFrame(rows)

    historical_selected = {
        name: classification_metrics.select_first_valid(normalize_history(rows))
        for name, rows in historical_attempts.items()
    }
    for _name, _selected in historical_selected.items():
        print(_name, "selected:", len(_selected), "| valid:", int(_selected["valid"].sum()))
    return (historical_selected,)


@app.cell
def _(
    classification_metrics,
    historical_attempts,
    historical_selected,
    history_pilot_gold,
    pd,
):
    historical_classification = {}

    for _name, _selected in historical_selected.items():

        _, _metrics = classification_metrics.evaluate_classification(
            gold=history_pilot_gold,
            selected=_selected,
        )

        historical_classification[_name] = _metrics

    historical_summary = pd.DataFrame([
        {
            "experiment": name,
            "attempt_rows": len(historical_attempts[name]),
            "planned": scores["planned"],
            "attempted": scores["attempted"],
            "valid": scores["valid_predictions"],
            "correct": scores["correct_predictions"],
            "unresolved": scores["unresolved_attempted"],
            "accuracy_valid": scores["valid_only_accuracy"],
            "accuracy_planned": scores["correct_over_planned"],
            "macro_f1": scores["valid_only_macro_f1"],
        }
        for name, scores in historical_classification.items()
    ])

    print(
        historical_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    return (historical_classification,)


@app.cell
def _(
    historical_attempts,
    historical_classification,
    history_b1_gemini,
    history_b1_qwen,
    history_b2_gemini,
    history_b2_qwen,
    history_b2_reference,
):
    from math import isclose

    _label_order = ["SUPPORTED", "REFUTED", "NEI"]
    classification_references = {
        "B1_Gemini": {
            "attempt_rows": history_b1_gemini["metrics"]["inference_attempts"],
            "label_order": history_b1_gemini["metrics"]["labels"],
            "valid": history_b1_gemini["metrics"]["valid_predictions"],
            "correct": history_b1_gemini["metrics"]["correct_predictions"],
            "accuracy": history_b1_gemini["metrics"]["accuracy"],
            "macro_f1": history_b1_gemini["metrics"]["macro_f1"],
            "confusion_matrix": history_b1_gemini["metrics"]["confusion_matrix"],
        },

        "B1_Qwen": {
            "attempt_rows": history_b1_qwen["inference_attempts"],
            # Qwen's frozen report stored the matrix in the protocol order.
            "label_order": _label_order,
            "valid": history_b1_qwen["metrics"]["valid_predictions"],
            "correct": history_b1_qwen["metrics"]["correct_predictions"],
            "accuracy": history_b1_qwen["metrics"]["valid_only_accuracy"],
            "macro_f1": history_b1_qwen["metrics"]["valid_only_macro_f1"],
            "confusion_matrix": history_b1_qwen["confusion_matrix"],
        },
    }

    for _provider, _attempt_count in (
        ("gemini", history_b2_gemini["total_attempts"]),
        ("qwen", history_b2_qwen["attempted"]),
    ):
        _reference = history_b2_reference[
            "backbones"
        ][_provider]["classification"]

        classification_references[
            f"B2_{_provider.capitalize()}"
        ] = {
            "attempt_rows": _attempt_count,
            "label_order": _reference["label_order"],
            "valid": _reference["samples"],
            "correct": _reference["correct"],
            "accuracy": _reference["accuracy"],
            "macro_f1": _reference["macro_f1"],
            "confusion_matrix": _reference["confusion_matrix"],
            "per_class": _reference["classification_report"],
        }

    _expected_attempt_rows = {"B1_Gemini": 31, "B1_Qwen": 30, "B2_Gemini": 32, "B2_Qwen": 30}
    for _name, _expected in classification_references.items():
        assert len(historical_attempts[_name]) == _expected["attempt_rows"] == _expected_attempt_rows[_name]

        _actual = historical_classification[_name]

        assert _actual["label_order"] == _expected["label_order"] == _label_order
        assert _actual["planned"] == _actual["attempted"] == 30
        assert _actual["not_attempted"] == 0
        assert _actual["unresolved_attempted"] == 30 - _expected["valid"]
        assert _actual["valid_predictions"] == _expected["valid"]

        assert _actual["correct_predictions"] == _expected["correct"]

        assert isclose(
            _actual["valid_only_accuracy"],
            _expected["accuracy"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

        assert isclose(
            _actual["valid_only_macro_f1"],
            _expected["macro_f1"],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

        assert (
            _actual["confusion_matrix"]
            == _expected["confusion_matrix"]
        )

        assert isclose(
            _actual["correct_over_planned"],
            history_b1_qwen["metrics"]["correct_over_planned"]
            if _name == "B1_Qwen" else _expected["correct"] / 30,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        if "per_class" in _expected:
            for _label in _label_order:
                _actual_class = _actual["per_class"][_label]
                _expected_class = _expected["per_class"][_label]
                assert _actual_class["support"] == _expected_class["support"]
                for _metric, _reference_key in (("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")):
                    assert isclose(
                        _actual_class[_metric], _expected_class[_reference_key],
                        rel_tol=1e-12, abs_tol=1e-12,
                    )

        print(f"{_name}: ALL METRICS MATCH")

    assert historical_classification["B1_Qwen"]["correct_over_planned"] == 13 / 30
    classification_equivalence_passed = True

    print("\nHistorical Classification Reproduction: PASS")
    return (classification_equivalence_passed,)


if __name__ == "__main__":
    app.run()
