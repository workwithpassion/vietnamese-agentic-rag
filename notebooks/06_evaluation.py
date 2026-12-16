# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "datasets",
#     "marimo>=0.26.1",
#     "pandas",
#     "pydantic",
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


@app.cell
def _(pd):
    # R1 — Retrieval metric theory
    retrieval_demo_ranks = [1, 3, 5, None, None]
    retrieval_demo_available = [True, True, True, True, False]

    def demo_source_hit(rank, k):
        return int(rank is not None and rank <= k)

    def demo_reciprocal_rank(rank, k):
        if rank is None or rank > k:
            return 0.0
        return 1.0 / rank

    retrieval_demo_rows = pd.DataFrame({
        "record_id": ["A", "B", "C", "D", "E"],
        "source_available": retrieval_demo_available,
        "source_rank": retrieval_demo_ranks,
    })
    retrieval_demo_rows["source_hit@5"] = [
        demo_source_hit(rank, 5) for rank in retrieval_demo_ranks
    ]
    retrieval_demo_rows["rr@5"] = [
        demo_reciprocal_rank(rank, 5) for rank in retrieval_demo_ranks
    ]
    print(retrieval_demo_rows.to_string(index=False))
    return (retrieval_demo_rows,)


@app.cell
def _(retrieval_demo_rows):
    # R2 — Evaluation scopes
    retrieval_demo_scopes = {
        "all_records": retrieval_demo_rows,
        "available_source": retrieval_demo_rows.loc[
            retrieval_demo_rows["source_available"]
        ],
    }

    for _scope, _frame in retrieval_demo_scopes.items():
        print(_scope)
        print("Samples:", len(_frame))
        print("Hit@5:", _frame["source_hit@5"].mean())
        print("MRR@5:", _frame["rr@5"].mean())
        print()


@app.cell
def _(evaluation_root, pd):
    # R3 — Reuse the existing retrieval evaluator
    from pathlib import Path as RetrievalPath

    from evaluation import citation_metrics, diagnostics, retrieval_metrics
    from llm import schemas

    for _module, _relative_path in (
        (retrieval_metrics, "src/evaluation/retrieval_metrics.py"),
        (citation_metrics, "src/evaluation/citation_metrics.py"),
        (diagnostics, "src/evaluation/diagnostics.py"),
        (schemas, "src/llm/schemas.py"),
    ):
        _expected_path = (evaluation_root / _relative_path).resolve()
        if RetrievalPath(_module.__file__).resolve() != _expected_path:
            raise ImportError(f"Wrong source for {_module.__name__}. Check the root and restart the kernel.")

    retrieval_demo_gold = pd.DataFrame([
        {"record_id": "A", "verdict": "SUPPORTED", "source_document_id": "S001"},
        {"record_id": "B", "verdict": "REFUTED", "source_document_id": "S002"},
        {"record_id": "C", "verdict": "NEI", "source_document_id": "S003"},
        {"record_id": "D", "verdict": "SUPPORTED", "source_document_id": "S004"},
        {"record_id": "E", "verdict": "NEI", "source_document_id": None},
    ])

    retrieval_demo_predictions = pd.DataFrame([
        {"record_id": "A", "retrieved_ids": ["S001", "X1", "X2", "X3", "X4"]},
        {"record_id": "B", "retrieved_ids": ["X1", "X2", "S002", "X3", "X4"]},
        {"record_id": "C", "retrieved_ids": ["X1", "X2", "X3", "X4", "S003"]},
        {"record_id": "D", "retrieved_ids": ["X1", "X2", "X3", "X4", "X5"]},
        {"record_id": "E", "retrieved_ids": ["X1", "X2", "X3", "X4", "X5"]},
    ])

    retrieval_existing_rows, retrieval_existing_summary = (
        retrieval_metrics.evaluate_retrieval(
            retrieval_demo_gold, retrieval_demo_predictions,
        )
    )

    print(retrieval_existing_rows[
        ["record_id", "verdict", "source_available", "source_rank", "reciprocal_rank"]
    ].to_string(index=False))
    print()
    print(pd.DataFrame(retrieval_existing_summary).to_string(index=False))
    return citation_metrics, diagnostics, retrieval_demo_gold, retrieval_demo_predictions, retrieval_metrics


@app.cell
def _(pd, retrieval_demo_gold, retrieval_demo_predictions, retrieval_metrics):
    # R4 - Configurable cutoffs at an explicitly recorded depth
    _, retrieval_cutoff_demo = retrieval_metrics.evaluate_retrieval_observations(
        retrieval_demo_gold, retrieval_demo_predictions, retrieval_depth=5, cutoffs=(1, 3, 5),
    )
    print(pd.DataFrame(retrieval_cutoff_demo).to_string(index=False))


@app.cell
def _(citation_metrics, pd):
    # R5 - Reuse the evidence schema and validator through the citation evaluator
    citation_demo_cases = [
        {"case": "valid_supported", "verdict": "SUPPORTED", "evidence_ids": ["S001"]},
        {"case": "valid_id_irrelevant_content", "verdict": "SUPPORTED", "evidence_ids": ["S002"]},
        {"case": "unknown_id", "verdict": "SUPPORTED", "evidence_ids": ["S999"]},
        {"case": "missing_evidence", "verdict": "REFUTED", "evidence_ids": []},
        {"case": "valid_nei", "verdict": "NEI", "evidence_ids": []},
        {"case": "invalid_nei", "verdict": "NEI", "evidence_ids": ["S001"]},
    ]

    _gold = pd.DataFrame([
        {"record_id": case["case"], "source_document_id": "S001"}
        for case in citation_demo_cases
    ])
    _selected = pd.DataFrame([
        {
            "record_id": case["case"],
            "status": "ok",
            "parsed": {
                "verdict": case["verdict"],
                "explanation": "Demo prediction",
                "evidence_ids": case["evidence_ids"],
            },
            "retrieved_ids": ["S001", "S002"],
        }
        for case in citation_demo_cases
    ])
    citation_demo_frame, citation_demo_metrics = citation_metrics.evaluate_citations(_gold, _selected)
    print(citation_demo_frame[
        ["record_id", "predicted_verdict", "cited_ids", "structured_output_valid",
         "citation_contract_valid", "validation_error"]
    ].to_string(index=False))
    return citation_demo_frame, citation_demo_metrics


@app.cell
def _(citation_demo_frame, citation_demo_metrics):
    # R6 - Citation ID matches and citation counts
    print(citation_demo_frame[
        ["record_id", "source_cited", "source_citation_eligible", "raw_cited_count", "distinct_cited_count"]
    ].to_string(index=False))
    for _key, _value in citation_demo_metrics.items():
        print(f"{_key}: {_value}")


@app.cell
def _(pd):
    # R7 — Diagnostic records
    retrieval_diagnostic_demo = pd.DataFrame([
        {"record_id": "A", "source_available": True, "source_hit": True,
         "attempted": True, "valid": True, "correct": True},
        {"record_id": "B", "source_available": True, "source_hit": True,
         "attempted": True, "valid": True, "correct": False},
        {"record_id": "C", "source_available": True, "source_hit": False,
         "attempted": True, "valid": True, "correct": True},
        {"record_id": "D", "source_available": True, "source_hit": False,
         "attempted": True, "valid": True, "correct": False},
        {"record_id": "E", "source_available": True, "source_hit": True,
         "attempted": True, "valid": False, "correct": False},
        {"record_id": "F", "source_available": True, "source_hit": None,
         "attempted": False, "valid": False, "correct": False},
        {"record_id": "G", "source_available": False, "source_hit": False,
         "attempted": True, "valid": True, "correct": True},
        {"record_id": "H", "source_available": True, "source_hit": None,
         "attempted": True, "valid": True, "correct": False},
    ])
    print(retrieval_diagnostic_demo.to_string(index=False))
    return (retrieval_diagnostic_demo,)


@app.cell
def _(diagnostics, retrieval_diagnostic_demo):
    # R8 - Assign groups using the shared precedence and validated alignment
    _classification = retrieval_diagnostic_demo[["record_id", "attempted", "valid", "correct"]].assign(
        source_document_id=retrieval_diagnostic_demo["source_available"].map({True: "S001", False: None})
    )
    _observations = retrieval_diagnostic_demo.loc[
        retrieval_diagnostic_demo["source_hit"].notna(), ["record_id", "source_available", "source_hit"]
    ]
    retrieval_diagnostic_scored, retrieval_diagnostic_summary = diagnostics.diagnose_retrieval_classification(
        _classification, _observations,
    )
    print(retrieval_diagnostic_scored[["record_id", "diagnostic_group"]].to_string(index=False))
    print(retrieval_diagnostic_summary["group_counts"])
    return (retrieval_diagnostic_summary,)


@app.cell
def _(pd, retrieval_diagnostic_summary):
    # R9 - Conditional accuracy and exclusions
    print(pd.DataFrame(retrieval_diagnostic_summary["conditional_accuracy"]).T.to_string())
    print("Excluded from conditional analysis:", retrieval_diagnostic_summary["excluded_records"])
    print(retrieval_diagnostic_summary["exclusion_counts"])


@app.cell
def _(
    historical_attempts, historical_selected, history_b2_gemini, history_b2_qwen,
    history_b2_reference, history_pilot_gold, pd,
):
    # R10 - Project the raw row selected by classification into retrieval and citation inputs
    def normalize_b2_attempts(raw_attempts, selected, top_k):
        assert selected["attempt_index"].is_unique
        for attempt in raw_attempts:
            documents = attempt["retrieved_documents"]
            assert len(documents) == attempt["retrieved_count"] <= top_k
            assert [doc["document_id"] for doc in documents] == attempt["retrieved_ids"]
            assert [doc["rank"] for doc in documents] == list(range(1, len(documents) + 1))
            assert len(set(attempt["retrieved_ids"])) == len(documents)

        records = []
        for row in selected.itertuples(index=False):
            assert 1 <= row.attempt_index <= len(raw_attempts)
            raw = raw_attempts[row.attempt_index - 1]
            assert (raw["record_id"], raw["status"]) == (row.record_id, row.status)
            assert row.valid and row.status == "ok"
            assert raw["predicted_verdict"] == row.predicted_verdict == raw["parsed"]["verdict"]
            records.append({
                "record_id": row.record_id,
                "status": raw["status"],
                "retrieved_ids": raw["retrieved_ids"],
                "parsed": raw["parsed"],
            })
        return pd.DataFrame(records)

    b2_retrieval_top_k = history_b2_reference["experiment_configuration"]["top_k"]
    assert b2_retrieval_top_k == history_b2_reference["retrieval_configuration"]["top_k"] == 5
    for _checkpoint in (history_b2_gemini, history_b2_qwen):
        assert _checkpoint["experiment_configuration"]["top_k"] == b2_retrieval_top_k

    b2_selected_inputs = {
        name: normalize_b2_attempts(historical_attempts[name], historical_selected[name], b2_retrieval_top_k)
        for name in ("B2_Gemini", "B2_Qwen")
    }
    for _name, _selected in b2_selected_inputs.items():
        assert set(_selected["record_id"]) == set(history_pilot_gold["record_id"])
        print(_name, "| raw attempts:", len(historical_attempts[_name]), "| selected:", len(_selected))
    return b2_retrieval_top_k, b2_selected_inputs


@app.cell
def _(b2_retrieval_top_k, b2_selected_inputs, citation_metrics, history_pilot_gold, pd, retrieval_metrics):
    # R11 - Historical retrieval and citation metrics
    b2_retrieval_frames = {}
    b2_retrieval_scopes = {}
    b2_citation_frames = {}
    b2_citation_summaries = {}
    for _name, _selected in b2_selected_inputs.items():
        _ranked, _scopes = retrieval_metrics.evaluate_retrieval_observations(
            history_pilot_gold, _selected, retrieval_depth=b2_retrieval_top_k, cutoffs=(1, 3, 5),
        )
        _audited, _citation_summary = citation_metrics.evaluate_citations(history_pilot_gold, _selected)
        b2_retrieval_frames[_name] = _ranked
        b2_retrieval_scopes[_name] = {scope["scope"]: scope for scope in _scopes}
        b2_citation_frames[_name] = _audited
        b2_citation_summaries[_name] = _citation_summary

    print(pd.DataFrame({name: scopes["all_dev"] for name, scopes in b2_retrieval_scopes.items()}).to_string())
    print(pd.DataFrame(b2_citation_summaries).to_string())
    return b2_citation_frames, b2_citation_summaries, b2_retrieval_frames, b2_retrieval_scopes


@app.cell
def _(b2_retrieval_frames, classification_metrics, diagnostics, historical_selected, history_pilot_gold, pd):
    # R12 - Historical diagnostics
    b2_diagnostic_frames = {}
    b2_diagnostic_summaries = {}
    for _name, _retrieval in b2_retrieval_frames.items():
        _classification, _ = classification_metrics.evaluate_classification(
            history_pilot_gold, historical_selected[_name],
        )
        _rows, _summary = diagnostics.diagnose_retrieval_classification(_classification, _retrieval)
        b2_diagnostic_frames[_name] = _rows
        b2_diagnostic_summaries[_name] = _summary

    print(pd.DataFrame({name: summary["group_counts"] for name, summary in b2_diagnostic_summaries.items()}))
    for _name, _summary in b2_diagnostic_summaries.items():
        print(_name, _summary["conditional_accuracy"])
    return b2_diagnostic_frames, b2_diagnostic_summaries


@app.cell
def _(
    b2_citation_frames, b2_citation_summaries, b2_diagnostic_frames, b2_diagnostic_summaries,
    b2_retrieval_frames, b2_retrieval_scopes, historical_attempts, history_b2_reference, pd,
):
    # R13 - Compare published aggregates and verify newly derived metrics independently
    from math import isclose as retrieval_isclose

    def _assert_rate(actual, expected):
        assert retrieval_isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)

    for _provider, _attempts, _total_cited, _eligible, _source_cited, _miss_correct in (
        ("gemini", 32, 26, 24, 21, 0),
        ("qwen", 30, 33, 22, 18, 1),
    ):
        _name = f"B2_{_provider.capitalize()}"
        _backbone = history_b2_reference["backbones"][_provider]
        _expected = _backbone["retrieval"]
        _reference = _backbone["record_diagnostics"]
        _scopes = b2_retrieval_scopes[_name]
        _all = _scopes["all_dev"]
        _available = _scopes["available_dev"]
        _citation = b2_citation_summaries[_name]
        _diagnostics = b2_diagnostic_summaries[_name]

        assert len(historical_attempts[_name]) == _attempts
        assert _all["planned"] == _all["num_samples"] == _expected["samples"] == 30
        assert _available["planned"] == _available["num_samples"] == _expected["source_available"] == 30
        assert _all["retrieval_unobserved"] == 0
        assert _all["hits@5"] == _expected["source_hits_at_5"] == 29
        assert _citation["checked_predictions"] == _citation["citation_valid_count"] == _expected["citation_valid_count"] == 30
        assert _citation["citation_invalid_count"] == 0
        assert _citation["total_cited_ids"] == _expected["total_cited_ids"] == _total_cited
        _assert_rate(_all["hit@5"], _expected["source_hit_at_5_all"])
        _assert_rate(_available["hit@5"], _expected["source_hit_at_5_available"])
        _assert_rate(_all["mean_retrieved_documents"], _expected["mean_retrieved_documents"])
        _assert_rate(_all["mean_retrieved_documents"], 5)
        _assert_rate(_citation["citation_valid_rate"], _expected["citation_valid_rate"])
        _assert_rate(_citation["citation_valid_rate"], 1)

        for _label, _label_report in _expected["source_hit_by_gold_verdict"].items():
            _scope = _scopes[f"available_{_label.lower()}"]
            assert _scope["num_samples"] == _label_report["samples"] == 10
            assert _scope["hits@5"] == _label_report["hits"] == (9 if _label == "NEI" else 10)
            _assert_rate(_scope["hit@5"], _label_report["hit_at_5"])

        _ranked = b2_retrieval_frames[_name]
        _audited = b2_citation_frames[_name]
        _combined = b2_diagnostic_frames[_name]
        for _rank, _audit, _row, _frozen in zip(
            _ranked.itertuples(index=False), _audited.itertuples(index=False),
            _combined.itertuples(index=False), _reference, strict=True,
        ):
            assert _rank.record_id == _audit.record_id == _row.record_id == _frozen["record_id"]
            assert _row.attempted and _row.valid and _audit.citation_contract_valid
            assert _row.verdict == _frozen["gold_verdict"]
            assert _row.predicted_verdict == _audit.predicted_verdict == _frozen["predicted_verdict"]
            assert _row.correct == _frozen["correct"]
            assert _row.source_document_id == _frozen["source_document_id"]
            assert (None if _rank.source_rank is pd.NA else _rank.source_rank) == _frozen["source_rank"]
            assert _rank.source_hit == _frozen["source_hit_at_5"]
            assert _rank.retrieved_ids == _frozen["retrieved_ids"]
            assert _audit.cited_ids == _frozen["cited_ids"]
            assert _audit.explanation == _frozen["explanation"]

        # The report stores Hit@5 aggregates. Other cutoffs and MRR come from stored ranks.
        for _k, _hits, _mrr in ((1, 22, 22/30), (3, 29, 5/6), (5, 29, 5/6)):
            _ranks = [r["source_rank"] for r in _reference if r["source_rank"] is not None and r["source_rank"] <= _k]
            assert _all[f"hits@{_k}"] == len(_ranks) == _hits
            _assert_rate(_all[f"hit@{_k}"], _hits / 30)
            _assert_rate(_all[f"mrr@{_k}"], sum(1/rank for rank in _ranks) / len(_reference))
            _assert_rate(_all[f"mrr@{_k}"], _mrr)

        _eligible_rows = [
            r for r in _reference
            if r["predicted_verdict"] in ("SUPPORTED", "REFUTED") and r["source_document_id"] is not None
        ]
        assert _citation["eligible_source_citation_predictions"] == len(_eligible_rows) == _eligible
        assert _citation["source_cited_count"] == sum(
            r["source_document_id"] in r["cited_ids"] for r in _eligible_rows
        ) == _source_cited
        _assert_rate(_citation["source_citation_hit_rate"], _source_cited / _eligible)
        _assert_rate(
            _citation["mean_cited_documents_valid"],
            sum(len(set(r["cited_ids"])) for r in _reference) / len(_reference),
        )
        _assert_rate(_citation["mean_cited_documents_valid"], _total_cited / 30)

        assert _diagnostics["excluded_records"] == 0
        for _outcome, _total, _correct in (("hit", 29, 22), ("miss", 1, _miss_correct)):
            _condition = _diagnostics["conditional_accuracy"][_outcome]
            _frozen_group = [r for r in _reference if r["source_hit_at_5"] == (_outcome == "hit")]
            assert _condition["samples"] == len(_frozen_group) == _total
            assert _condition["correct_count"] == sum(r["correct"] for r in _frozen_group) == _correct
            assert _diagnostics["group_counts"][f"{_outcome}_correct"] == _correct
            assert _diagnostics["group_counts"][f"{_outcome}_incorrect"] == _total - _correct
            _assert_rate(_condition["accuracy"], _correct / _total)

        print(f"{_name}: HISTORICAL AND DERIVED RETRIEVAL METRICS MATCH")

    retrieval_equivalence_passed = True
    print("\nHistorical Retrieval Reproduction: PASS")
    return (retrieval_equivalence_passed,)


@app.cell
def _(pd):
    # C1 — Token usage accounting
    resource_demo_attempts = pd.DataFrame([
        {"record_id": "A", "attempt_index": 1, "status": "error", "predicted_verdict": None, "total_tokens": None},
        {"record_id": "B", "attempt_index": 2, "status": "ok", "predicted_verdict": "REFUTED", "total_tokens": 800},
        {"record_id": "C", "attempt_index": 3, "status": "error", "predicted_verdict": None, "total_tokens": 600},
        {"record_id": "A", "attempt_index": 4, "status": "ok", "predicted_verdict": "SUPPORTED", "total_tokens": 700},
        {"record_id": "C", "attempt_index": 5, "status": "ok", "predicted_verdict": "NEI", "total_tokens": 900},
    ])
    print(resource_demo_attempts.to_string(index=False))
    return (resource_demo_attempts,)


@app.cell
def _(evaluation_root, resource_demo_attempts):
    # C2 - Missing-aware resource summary
    from pathlib import Path as ResourcePath

    from evaluation import reliability_metrics, resource_metrics

    for _module in (resource_metrics, reliability_metrics):
        _expected = evaluation_root / "src/evaluation" / f"{_module.__name__.split('.')[-1]}.py"
        if ResourcePath(_module.__file__).resolve() != _expected.resolve():
            raise ImportError(f"Wrong source for {_module.__name__}. Check the root and restart the kernel.")
    _, _summary = resource_metrics.evaluate_resources(resource_demo_attempts)
    resource_demo_summary = _summary["total_tokens"]
    for _key in ("total_observations", "observed_count", "missing_count", "recorded_total",
                 "observed_mean", "observation_rate"):
        print(f"{_key}: {resource_demo_summary[_key]}")
    return reliability_metrics, resource_demo_summary, resource_metrics


@app.cell
def _(resource_demo_summary):
    # C3 - Compare all attempts with selected-valid accounting
    for _key in ("recorded_total", "selected_valid_total", "observed_mean",
                 "mean_per_valid_prediction", "observed_cost_per_completed_record"):
        print(f"{_key}: {resource_demo_summary[_key]}")


@app.cell
def _(resource_demo_attempts):
    # C4 — Simulate call accounting
    resource_demo_calls = resource_demo_attempts.assign(
        retrieval_calls=[1, 2, 1, 2, 3],
        generation_calls=[1, 3, 2, 3, 4],
    )
    print(resource_demo_calls[
        ["record_id", "attempt_index", "status", "retrieval_calls", "generation_calls"]
    ].to_string(index=False))
    return (resource_demo_calls,)


@app.cell
def _(pd, resource_demo_calls, resource_metrics):
    # C5 - Recorded call metrics
    _, resource_call_summaries = resource_metrics.evaluate_resources(resource_demo_calls)
    print(pd.DataFrame({
        _field: resource_call_summaries[_field]
        for _field in ("retrieval_calls", "generation_calls")
    }).to_string())
    return (resource_call_summaries,)


@app.cell
def _(pd, resource_call_summaries):
    # C6 - Failed-attempt consumption
    _fields = ("total_tokens", "retrieval_calls", "generation_calls")
    _metrics = ("failed_recorded_total", "failed_missing_count", "observed_failure_cost_share")
    print(pd.DataFrame({
        _field: {key: resource_call_summaries[_field][key] for key in _metrics}
        for _field in _fields
    }).to_string())


@app.cell
def _(resource_demo_calls):
    # C7 — Simulate latency records
    resource_demo_latency = resource_demo_calls.assign(
        latency_seconds=[0.4, 1.2, 0.8, 1.0, 1.5],
        pipeline_seconds=[0.5, 1.4, 0.9, 1.3, 1.8],
    )
    print(resource_demo_latency[
        ["record_id", "attempt_index", "status", "latency_seconds", "pipeline_seconds"]
    ].to_string(index=False))
    return (resource_demo_latency,)


@app.cell
def _(pd, resource_demo_latency, resource_metrics):
    # C8 - Inference latency and pipeline time are separate accounting fields
    _selected, _summaries = resource_metrics.evaluate_resources(resource_demo_latency)
    resource_latency_valid = _selected.loc[_selected["valid"]]
    print(pd.DataFrame({
        _field: _summaries[_field] for _field in resource_metrics.LATENCY_FIELDS
    }).to_string())
    return (resource_latency_valid,)


@app.cell
def _(pd, resource_demo_latency, resource_latency_valid, resource_metrics):
    # C9 - Linear percentiles by timing field and scope
    _distribution = {
        (_field, _scope): resource_metrics.summarize_latency_distribution(_frame[_field])
        for _field in resource_metrics.LATENCY_FIELDS
        for _scope, _frame in (("all_attempts", resource_demo_latency), ("selected_valid", resource_latency_valid))
    }
    print(pd.DataFrame(_distribution).T.to_string())


@app.cell
def _(pd, reliability_metrics, resource_demo_latency):
    # C10 - First and final reliability records
    resource_demo_gold = pd.DataFrame([
        {"record_id": "A", "verdict": "SUPPORTED"},
        {"record_id": "B", "verdict": "REFUTED"},
        {"record_id": "C", "verdict": "NEI"},
        {"record_id": "D", "verdict": "SUPPORTED"},
    ])
    _rows, resource_reliability_summary = reliability_metrics.evaluate_reliability(
        resource_demo_gold, resource_demo_latency,
    )
    print(_rows[[
        "record_id", "attempted", "first_valid", "first_correct",
        "final_valid", "final_correct", "recovered",
    ]].to_string(index=False))
    return (resource_reliability_summary,)


@app.cell
def _(resource_reliability_summary):
    # C11 - Reliability counts
    for _key, _value in resource_reliability_summary.items():
        if not _key.endswith(("_rate", "_coverage", "_all")):
            print(f"{_key}: {_value}")


@app.cell
def _(resource_reliability_summary):
    # C12 - Rates and their denominators
    for _key, _value in resource_reliability_summary.items():
        if _key.endswith(("_rate", "_coverage", "_all")):
            print(f"{_key}: {_value}")


@app.cell
def _(resource_reliability_summary):
    # C13 — Reliability invariants
    assert resource_reliability_summary["planned"] == resource_reliability_summary["unique_attempted"] + resource_reliability_summary["not_attempted"]
    assert resource_reliability_summary["unique_attempted"] == resource_reliability_summary["final_valid_predictions"] + resource_reliability_summary["unresolved_attempted"]
    assert resource_reliability_summary["final_valid_predictions"] == resource_reliability_summary["first_attempt_success_count"] + resource_reliability_summary["recovered_records"]
    assert resource_reliability_summary["first_attempt_failed_records"] == resource_reliability_summary["recovered_records"] + resource_reliability_summary["unresolved_attempted"]
    assert resource_reliability_summary["total_attempts"] == resource_reliability_summary["unique_attempted"] + resource_reliability_summary["additional_attempts"]
    print("Reliability Invariants: PASS")


@app.cell
def _(historical_attempts, pd, resource_metrics):
    # C14 — Normalize historical resource records
    def normalize_resource_history(experiment_name, raw_attempts):
        rows = []
        for index, raw in enumerate(raw_attempts, start=1):
            row = {
                "record_id": raw["record_id"],
                "attempt_index": index,
                "status": raw["status"],
                "predicted_verdict": raw.get("predicted_verdict"),
                "error_type": raw.get("error_type"),
                "error_code": raw.get("error_code"),
            }
            for field in resource_metrics.RESOURCE_FIELDS:
                row[field] = raw.get(field)
            if experiment_name.startswith("B1_"):
                row["pipeline_seconds"] = None
                row["retrieval_calls"] = 0
                row["generation_calls"] = 1
                row["call_count_origin"] = "derived_from_method_contract"
            else:
                row["call_count_origin"] = "recorded_attempt"
            rows.append(row)
        return pd.DataFrame(rows)

    resource_history_frames = {
        name: normalize_resource_history(name, attempts)
        for name, attempts in historical_attempts.items()
    }
    for _name, _frame in resource_history_frames.items():
        print(_name, "| attempts:", len(_frame), "| unique records:", _frame["record_id"].nunique())
    return (resource_history_frames,)


@app.cell
def _(historical_selected, pd, resource_history_frames, resource_metrics):
    # C15 - Historical attempt accounting and selection identity
    resource_history_selected = {}
    resource_history_summaries = {}
    for _name, _frame in resource_history_frames.items():
        _selected, _summary = resource_metrics.evaluate_resources(_frame)
        _columns = ["record_id", "attempt_index", "status", "predicted_verdict", "valid"]
        pd.testing.assert_frame_equal(
            _selected[_columns].reset_index(drop=True),
            historical_selected[_name][_columns].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
        resource_history_selected[_name] = _selected
        resource_history_summaries[_name] = _summary
    print(pd.DataFrame({
        name: metrics["total_tokens"] for name, metrics in resource_history_summaries.items()
    }).to_string())
    return resource_history_selected, resource_history_summaries


@app.cell
def _(history_pilot_gold, pd, reliability_metrics, resource_history_frames, resource_history_selected):
    # C16 - Historical reliability
    resource_history_reliability = {}
    for _name, _frame in resource_history_frames.items():
        _rows, _scores = reliability_metrics.evaluate_reliability(history_pilot_gold, _frame)
        _final = _rows.loc[_rows["attempted"], ["record_id", "final_attempt_index"]]
        _pairs = set(_final.itertuples(index=False, name=None))
        assert _pairs == set(resource_history_selected[_name][["record_id", "attempt_index"]].itertuples(
            index=False, name=None,
        ))
        resource_history_reliability[_name] = _scores
    print(pd.DataFrame(resource_history_reliability).to_string())
    return (resource_history_reliability,)


@app.cell
def _(pd, resource_history_frames, resource_history_selected, resource_metrics):
    # C17 - Historical latency distributions
    resource_history_latency = {}
    for _name, _frame in resource_history_frames.items():
        _selected = resource_history_selected[_name]
        _valid = _selected.loc[_selected["valid"]]
        for _field in resource_metrics.LATENCY_FIELDS:
            for _scope, _data in (("all_attempts", _frame), ("selected_valid", _valid)):
                resource_history_latency[_name, _field, _scope] = (
                    resource_metrics.summarize_latency_distribution(_data[_field])
                )
    print(pd.DataFrame(resource_history_latency).T.to_string())
    return (resource_history_latency,)


@app.cell
def _(
    evaluation_root, historical_attempts, historical_classification, historical_selected,
    history_b1_gemini, history_b1_qwen, history_b2_gemini, history_b2_qwen, history_b2_reference,
    pd, resource_history_latency, resource_history_reliability, resource_history_summaries, resource_metrics,
):
    # C18 - Verify frozen aggregates, independent raw statistics, and session timing
    import json as _resource_json
    from math import isclose as _resource_close
    from statistics import mean

    def _match(actual, expected):
        if isinstance(expected, float):
            assert actual is not None and _resource_close(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (actual, expected)
        else:
            assert actual == expected, (actual, expected)

    def _verify_usage(summary, reference):
        for field, frozen in reference.items():
            for metric, old_field in (
                ("observed_count", "observed_count"), ("missing_count", "missing_count"),
                ("recorded_total", "total"), ("observed_mean", "mean"),
            ):
                _match(summary[field][metric], frozen[old_field])

    _gemini_dir = evaluation_root / "experiments/results/b1/gemini"
    _initial = _resource_json.loads((_gemini_dir / "b1_gemini_dev_20261213T073956860076Z.json").read_bytes())
    _resume = _resource_json.loads((_gemini_dir / "b1_gemini_resume_recovered.json").read_bytes())
    _initial_raw = [
        _resource_json.loads(line) for line in (_gemini_dir / _initial["predictions_file"]).read_bytes().splitlines()
    ]
    _gemini_raw = _initial_raw + _resume["predictions"]
    assert _gemini_raw == historical_attempts["B1_Gemini"]
    assert len(_initial_raw) == _initial["inference_attempts"]
    assert len(_resume["predictions"]) == _resume["attempted"]
    _verify_usage(resource_metrics.evaluate_resources(pd.DataFrame([
        {**row, "attempt_index": index} for index, row in enumerate(_initial_raw, 1)
    ]))[1], _initial["usage"])
    _verify_usage(resource_history_summaries["B1_Qwen"], history_b1_qwen["usage"])

    _gemini_frozen = history_b1_gemini["metrics"]
    _gemini = resource_history_reliability["B1_Gemini"]
    for _key, _frozen in (
        ("planned", "planned"), ("total_attempts", "inference_attempts"),
        ("final_valid_predictions", "valid_predictions"), ("final_correct", "correct_predictions"),
        ("final_accuracy_all", "accuracy"),
    ):
        _match(_gemini[_key], _gemini_frozen[_frozen])
    assert sum(row.get("error_code") == 429 for row in _gemini_raw) == _gemini_frozen["http_429_attempts"]

    _qwen = resource_history_reliability["B1_Qwen"]
    _qwen_frozen = history_b1_qwen["metrics"]
    for _key, _frozen in (
        ("planned", "planned"), ("unique_attempted", "attempted"), ("not_attempted", "not_attempted"),
        ("final_valid_predictions", "valid_predictions"), ("failed_attempts", "inference_failures"),
        ("final_correct", "correct_predictions"), ("final_accuracy_all", "correct_over_planned"),
        ("attempt_coverage", "completion_rate"),
    ):
        _match(_qwen[_key], _qwen_frozen[_frozen])
    _match(_qwen["final_valid_predictions"] / _qwen["unique_attempted"], _qwen_frozen["valid_output_rate"])
    assert _qwen["total_attempts"] == history_b1_qwen["inference_attempts"]

    _sessions = {
        "B1_Gemini": [("initial", _initial), ("resume", _resume)],
        "B1_Qwen": [("initial", history_b1_qwen)],
        "B2_Gemini": [
            (report["session"]["started_at_utc"], report)
            for report in [history_b2_gemini["initial_report"], *history_b2_gemini["resume_reports"]]
        ],
        "B2_Qwen": [(history_b2_qwen["session"]["started_at_utc"], history_b2_qwen)],
    }
    assert [key for key, report in _sessions["B1_Gemini"]] == [
        report["session"] for report in history_b1_gemini["sessions"]
    ]
    resource_history_sessions = {
        name: resource_metrics.evaluate_session_resources(pd.DataFrame([
            {"session_id": key, "batch_seconds": report.get("batch_seconds"),
             "model_load_seconds": report.get("model_load_seconds")}
            for key, report in sessions
        ]))
        for name, sessions in _sessions.items()
    }

    for _provider in ("gemini", "qwen"):
        _name = f"B2_{_provider.capitalize()}"
        _backbone = history_b2_reference["backbones"][_provider]
        _frozen = _backbone["resources"]
        _sessions_actual = resource_history_sessions[_name]
        assert _sessions_actual["session_count"] == _frozen["sessions"]
        for (_, _raw), _report in zip(_sessions[_name], _backbone["sessions"], strict=True):
            for _key in ("session", "run_type", "attempted", "stop_reason", "batch_seconds", "model_load_seconds"):
                _match(_raw.get(_key), _report.get(_key))
            assert _raw["attempted"] == len(_raw["predictions"])
        assert [row for _, report in _sessions[_name] for row in report["predictions"]] == historical_attempts[_name]
        _match(_sessions_actual["batch_seconds"]["recorded_total"], _frozen["sum_batch_seconds"])

        for _key, _value in _frozen.items():
            if isinstance(_value, dict):
                _actual = resource_history_summaries[_name][_key]
                _match(_actual["missing_count"], _value["missing_attempts"])
                for _field in ("recorded_total", "mean_per_valid_prediction"):
                    _match(_actual[_field], _value[_field])
            elif _key not in ("sessions", "sum_batch_seconds"):
                _match(resource_history_reliability[_name][_key], _value)

    # Expected replay values include measures absent from the published aggregates.
    _reliability_keys = (
        "planned", "unique_attempted", "total_attempts", "failed_attempts", "first_attempt_success_count",
        "final_valid_predictions", "recovered_records", "unresolved_attempted", "additional_attempts",
        "first_attempt_correct", "final_correct", "recovery_rate",
    )
    _token_fields = ("total_tokens", "input_tokens", "output_tokens", "retrieval_calls", "generation_calls")
    _expected = {
        "B1_Gemini": ((30, 30, 31, 1, 29, 30, 1, 0, 1, 17, 18, 1), (7553, 5868, 1685, 0, 31), 1, 7553, 22.145268195006793, None),
        "B1_Qwen": ((30, 30, 30, 1, 29, 29, 0, 1, 0, 13, 13, 0), (8186, 6195, 1991, 0, 30), 0, 7919, 38.944911743001285, None),
        "B2_Gemini": ((30, 30, 32, 2, 28, 30, 2, 0, 2, 21, 22, 1), (21805, 19637, 2168, 32, 32), 2, 21805, 25.68715685600182, 26.524707757031138),
        "B2_Qwen": ((30, 30, 30, 0, 30, 30, 0, 0, 0, 23, 23, None), (21638, 19454, 2184, 30, 30), 0, 21638, 41.61022950399638, 42.17749733301753),
    }
    for _name, (_reliability, _totals, _missing, _valid_total, _latency, _pipeline) in _expected.items():
        _scores = resource_history_reliability[_name]
        for _key, _value in zip(_reliability_keys, _reliability, strict=True):
            _match(_scores[_key], _value)
        assert _scores["final_correct"] == historical_classification[_name]["correct_predictions"]
        _summary = resource_history_summaries[_name]
        for _field, _value in zip(_token_fields, _totals, strict=True):
            assert _summary[_field]["recorded_total"] == _value
        assert _summary["total_tokens"]["missing_count"] == _missing
        assert _summary["total_tokens"]["selected_valid_total"] == _valid_total
        _match(_summary["latency_seconds"]["recorded_total"], _latency)
        _match(_summary["pipeline_seconds"]["recorded_total"], _pipeline)

        _raw = _gemini_raw if _name == "B1_Gemini" else historical_attempts[_name]
        _valid_positions = historical_selected[_name].loc[historical_selected[_name]["valid"], "attempt_index"]
        _valid_raw = [_raw[index - 1] for index in _valid_positions]
        for _field in resource_metrics.RESOURCE_FIELDS:
            for _scope, _source in (("all_attempts", _raw), ("selected_valid", _valid_raw)):
                if _name.startswith("B1_") and _field in ("retrieval_calls", "generation_calls"):
                    _observed = [int(_field == "generation_calls")] * len(_source)
                elif _name.startswith("B1_") and _field == "pipeline_seconds":
                    _observed = []
                else:
                    _observed = [row[_field] for row in _source if row.get(_field) is not None]
                _count_key = "observed_count" if _scope == "all_attempts" else "selected_valid_observed_count"
                _total_key = "recorded_total" if _scope == "all_attempts" else "selected_valid_total"
                _mean_key = "observed_mean" if _scope == "all_attempts" else "mean_per_valid_prediction"
                assert _summary[_field][_count_key] == len(_observed)
                _match(_summary[_field][_total_key], sum(_observed) if _observed else None)
                _match(_summary[_field][_mean_key], mean(_observed) if _observed else None)

                if _field in resource_metrics.LATENCY_FIELDS:
                    _distribution = resource_history_latency[_name, _field, _scope]
                    assert _distribution["observed_count"] == len(_observed)
                    assert _distribution["missing_count"] == len(_source) - len(_observed)
                    _match(_distribution["max"], max(_observed) if _observed else None)
                    _match(_distribution["mean"], mean(_observed) if _observed else None)
                    _ordered = sorted(_observed)
                    for _metric, _q in (("p50", .50), ("p90", .90), ("p95", .95)):
                        _value = None
                        if _ordered:
                            _position = (len(_ordered) - 1) * _q
                            _lower = int(_position)
                            _upper = min(_lower + 1, len(_ordered) - 1)
                            _value = _ordered[_lower] + (_position - _lower) * (_ordered[_upper] - _ordered[_lower])
                        _match(_distribution[_metric], _value)
        print(f"{_name}: HISTORICAL AND DERIVED RESOURCE METRICS MATCH")

    _expected_sessions = {
        "B1_Gemini": (2, 11.062832136998622, 1, None, 2),
        "B1_Qwen": (1, 39.076946999997745, 0, 38.723642913999356, 0),
        "B2_Gemini": (3, 26.532805894006742, 0, None, 3),
        "B2_Qwen": (1, 42.185462269997515, 0, 3.196229257999221, 0),
    }
    for _name, (_count, _batch, _batch_missing, _load, _load_missing) in _expected_sessions.items():
        _timings = resource_history_sessions[_name]
        assert _timings["session_count"] == _count
        _match(_timings["batch_seconds"]["recorded_total"], _batch)
        _match(_timings["model_load_seconds"]["recorded_total"], _load)
        assert _timings["batch_seconds"]["missing_count"] == _batch_missing
        assert _timings["model_load_seconds"]["missing_count"] == _load_missing
        print(_name, _timings)

    for _key, _count in (
        ("planned", 120), ("total_attempts", 123), ("failed_attempts", 4),
        ("recovered_records", 3), ("final_valid_predictions", 119), ("unresolved_attempted", 1),
    ):
        assert sum(metrics[_key] for metrics in resource_history_reliability.values()) == _count

    resource_equivalence_passed = True
    print("Historical Resource Reproduction: PASS")
    return resource_equivalence_passed, resource_history_sessions


if __name__ == "__main__":
    app.run()
