# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "datasets",
#     "marimo>=0.26.1",
#     "numpy",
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
    return (
        classification_metrics,
        eval_dataset,
        eval_preflight,
        evaluation_root,
    )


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
        historical_attempts,
        history_b1_gemini,
        history_b1_qwen,
        history_b2_gemini,
        history_b2_qwen,
        history_b2_reference,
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
    historical_dataset_fingerprints = {
        "B1": _b1_fingerprints, "B2": _b2_fingerprints, "pilot": _pilot_hash,
    }
    return historical_dataset_fingerprints, history_pilot_gold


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
    return (
        citation_metrics,
        diagnostics,
        retrieval_demo_gold,
        retrieval_demo_predictions,
        retrieval_metrics,
    )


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
    historical_attempts,
    historical_selected,
    history_b2_gemini,
    history_b2_qwen,
    history_b2_reference,
    history_pilot_gold,
    pd,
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
def _(
    b2_retrieval_top_k,
    b2_selected_inputs,
    citation_metrics,
    history_pilot_gold,
    pd,
    retrieval_metrics,
):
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
    return (
        b2_citation_frames,
        b2_citation_summaries,
        b2_retrieval_frames,
        b2_retrieval_scopes,
    )


@app.cell
def _(
    b2_retrieval_frames,
    classification_metrics,
    diagnostics,
    historical_selected,
    history_pilot_gold,
    pd,
):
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
    b2_citation_frames,
    b2_citation_summaries,
    b2_diagnostic_frames,
    b2_diagnostic_summaries,
    b2_retrieval_frames,
    b2_retrieval_scopes,
    historical_attempts,
    history_b2_reference,
    pd,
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
def _(
    history_pilot_gold,
    pd,
    reliability_metrics,
    resource_history_frames,
    resource_history_selected,
):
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
def _(
    pd,
    resource_history_frames,
    resource_history_selected,
    resource_metrics,
):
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
    evaluation_root,
    historical_attempts,
    historical_classification,
    historical_selected,
    history_b1_gemini,
    history_b1_qwen,
    history_b2_gemini,
    history_b2_qwen,
    history_b2_reference,
    pd,
    resource_history_latency,
    resource_history_reliability,
    resource_history_summaries,
    resource_metrics,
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


@app.cell
def _(evaluation_root, classification_equivalence_passed, retrieval_equivalence_passed, resource_equivalence_passed, historical_classification, resource_history_summaries, resource_history_reliability):
    # U1 — Evaluator readiness
    from pathlib import Path as UnifiedPath

    from evaluation import reporting

    if UnifiedPath(reporting.__file__).resolve() != (evaluation_root / "src/evaluation/reporting.py").resolve():
        raise ImportError("Wrong evaluation.reporting source")

    def unified_require(condition, message):
        if not condition:
            raise ValueError(message)

    unified_require(classification_equivalence_passed and retrieval_equivalence_passed and resource_equivalence_passed, 'Unified evaluation check failed in U1')
    unified_experiment_names = ("B1_Gemini", "B1_Qwen", "B2_Gemini", "B2_Qwen")
    unified_require(set(unified_experiment_names) == set(historical_classification) == set(resource_history_summaries) == set(resource_history_reliability), 'Unified evaluation check failed in U1')
    for _name in unified_experiment_names:
        print(f"{_name}: READY")
    print("\nEvaluator Readiness: PASS")
    return reporting, unified_experiment_names, unified_require


@app.cell
def _(unified_experiment_names, historical_classification, resource_history_summaries, resource_history_reliability, pd):
    # U2 — Unified comparison summary
    unified_summary_rows = []
    for _name in unified_experiment_names:
        _c = historical_classification[_name]
        _r = resource_history_summaries[_name]
        _s = resource_history_reliability[_name]
        unified_summary_rows.append({
            "experiment": _name, "planned": _s["planned"], "valid_predictions": _s["final_valid_predictions"],
            "accuracy_valid": _c["valid_only_accuracy"], "accuracy_planned": _c["correct_over_planned"],
            "macro_f1_valid": _c["valid_only_macro_f1"], "total_attempts": _s["total_attempts"],
            "failed_attempts": _s["failed_attempts"], "final_completion": _s["final_completion_rate"],
            "recorded_total_tokens": _r["total_tokens"]["recorded_total"],
            "token_observation_rate": _r["total_tokens"]["observation_rate"],
            "mean_tokens_valid": _r["total_tokens"]["mean_per_valid_prediction"],
            "total_retrieval_calls": _r["retrieval_calls"]["recorded_total"],
            "total_generation_calls": _r["generation_calls"]["recorded_total"],
        })
    unified_summary_frame = pd.DataFrame(unified_summary_rows)
    print(unified_summary_frame.T.to_string(header=False))
    return (unified_summary_frame,)


@app.cell
def _(unified_experiment_names, unified_summary_frame, b2_retrieval_scopes, b2_citation_summaries, b2_diagnostic_summaries, pd):
    # U3 — Metric applicability
    unified_retrieval_rows = []
    for _name in unified_experiment_names:
        _applicable = _name in b2_retrieval_scopes
        _row = {"experiment": _name, "retrieval_applicable": _applicable}
        if _applicable:
            _r = b2_retrieval_scopes[_name]["all_dev"]
            _c = b2_citation_summaries[_name]
            _d = b2_diagnostic_summaries[_name]
            _row.update({key: _r[key] for key in ("hit@1", "hit@3", "hit@5", "mrr@5")})
            _row.update({"citation_valid_rate": _c["citation_valid_rate"],
                         "source_citation_hit_rate": _c["source_citation_hit_rate"],
                         "accuracy_given_source_hit": _d["conditional_accuracy"]["hit"]["accuracy"]})
        else:
            _row.update(dict.fromkeys(("hit@1", "hit@3", "hit@5", "mrr@5", "citation_valid_rate",
                                        "source_citation_hit_rate", "accuracy_given_source_hit")))
        unified_retrieval_rows.append(_row)
    unified_retrieval_frame = pd.DataFrame(unified_retrieval_rows)
    unified_comparison_frame = unified_summary_frame.merge(unified_retrieval_frame, on="experiment", how="left", validate="one_to_one")
    print(unified_retrieval_frame.to_string(index=False))
    return (unified_comparison_frame,)


@app.cell
def _(unified_require, unified_experiment_names, history_b1_gemini, history_b1_qwen, history_b2_reference, history_b2_gemini, history_b2_qwen):
    # U4 — Historical experiment metadata
    import json as _metadata_json
    from hashlib import sha256 as _prompt_sha256

    unified_metadata = {}
    unified_prompt_fingerprints = {}
    for _source in (history_b1_gemini, history_b1_qwen, history_b2_reference, history_b2_gemini, history_b2_qwen):
        _digest = _prompt_sha256(_metadata_json.dumps(_source["prompt"], ensure_ascii=False, sort_keys=True).encode())
        unified_require(_digest.hexdigest() == _source["prompt_sha256"], "Frozen prompt fingerprint mismatch")
    for _name in unified_experiment_names:
        _method, _provider_name = _name.split("_")
        _provider = _provider_name.lower()
        if _method == "B1":
            _report = history_b1_gemini if _provider == "gemini" else history_b1_qwen
            _model_config = _report["model_configuration"]
            _pilot_ids = _report["sampling"]["record_ids"]
            _fingerprint = _report["sampling"]["fingerprint"]
            _split = _report["split"]
            _depth = None
        else:
            _report = history_b2_reference
            _model_config = _report["backbones"][_provider]["model_configuration"]
            _pilot_ids = _report["pilot_record_ids"]
            _fingerprint = _report["pilot_fingerprint"]
            _split = _report["experiment_configuration"]["split"]
            _depth = _report["experiment_configuration"]["top_k"]
        unified_metadata[_name] = {
            "experiment": _name, "method": _method, "provider": _provider,
            "dataset_id": _report["dataset_id"], "dataset_revision": _report["dataset_revision"],
            "dataset_fingerprints": _report["dataset_fingerprints"], "split": _split,
            "planned_samples": len(_pilot_ids), "pilot_record_ids": _pilot_ids,
            "pilot_fingerprint": _fingerprint, "model_configuration": _model_config,
            "prompt_sha256": _report["prompt_sha256"], "retrieval_depth": _depth,
            "historical_report_generated_at_utc": _report["generated_at_utc"],
            "historical_report_kind": _report.get("report_kind"),
            "historical_run_type": _report.get("run_type"),
            "evaluation_scope": "historical_development_pilot",
            "result_status": _report.get("result_status", "preliminary_pilot_only"),
            "retrieval_configuration": _report.get("retrieval_configuration"),
        }
        unified_prompt_fingerprints[_name] = _prompt_sha256(
            _metadata_json.dumps(_report["prompt"], ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        print(_name, "| model:", _model_config["model"], "| split:", _split,
              "| samples:", len(_pilot_ids), "| retrieval depth:", _depth)
    print("\nExperiment Metadata: PASS")
    return unified_metadata, unified_prompt_fingerprints


@app.cell
def _(
    unified_metadata, evaluation_root, eval_preflight, history_b1_gemini,
    history_b1_qwen, history_b2_reference, resource_history_sessions, unified_require,
):
    # U5 - Frozen artifact references and separate evaluation provenance
    unified_artifact_paths = {
        "B1_Gemini": [
            "b1/gemini/b1_gemini_consolidated_historical.json",
            "b1/gemini/b1_gemini_dev_20261213T073956860076Z.json",
            "b1/gemini/b1_gemini_predictions_20261213T073956860076Z.jsonl",
            "b1/gemini/b1_gemini_resume_recovered.json",
        ],
        "B1_Qwen": [
            "b1/qwen/b1_qwen_dev_20261213T085335345309Z.json",
            "b1/qwen/b1_qwen_predictions_20261213T085335345309Z.jsonl",
        ],
        "B2_Gemini": ["b2/b2_gemini_checkpoint_complete.json", "b2/b2_dev_pilot_evaluation_20261213T130312839572Z.json"],
        "B2_Qwen": ["b2/b2_qwen_checkpoint_complete.json", "b2/b2_dev_pilot_evaluation_20261213T130312839572Z.json"],
    }
    _frozen_hashes = {
        "b1/gemini/b1_gemini_consolidated_historical.json": ("25607dde83c7f8193c6563119722074c902d8fed5c2016ae5675ec232b9e0207", 47285),
        "b1/gemini/b1_gemini_dev_20261213T073956860076Z.json": ("d88c7fc8098a46128de97dc11c753e9fbb07bacf3cb47f6c82ad379cf83c42f6", 5232),
        "b1/gemini/b1_gemini_predictions_20261213T073956860076Z.jsonl": ("67b7559b1135611baa95fe92a8c034902063e4d397ecd55cc8cd588c82c6222c", 14155),
        "b1/gemini/b1_gemini_resume_recovered.json": ("a8cb781dac869ff60e11bc23c3f04250dd1af5f4752ac69753560fcd69b0ff6b", 17969),
        "b1/qwen/b1_qwen_dev_20261213T085335345309Z.json": ("e022de7884600eb5ff2711d76f8bcd6128802e21cd5240d2621121252fba3e85", 5538),
        "b1/qwen/b1_qwen_predictions_20261213T085335345309Z.jsonl": ("e9f37613e506a4f49de9893b218a16798c16d390adcc5b5b070a98c2695b582d", 30518),
        "b2/b2_gemini_checkpoint_complete.json": ("c0d1be70a2084f6bf16e136ccb9167aaee8bc2b538b0873ff74f08cd599d3d94", 327569),
        "b2/b2_qwen_checkpoint_complete.json": ("a342f5d5c79cc733e49f0c98dbc0d6e18910314a0d8206c2cdc06a979667f98b", 103337),
        "b2/b2_dev_pilot_evaluation_20261213T130312839572Z.json": ("d89446763390c9465e96f8c41f23f36fb5fe11e53cabd8cdf86c3b8f727564bf", 60058),
    }
    unified_expected_artifacts = {
        "experiments/results/" + name: {
            "sha256": digest, "size_bytes": size, "hash_kind": "raw_file_sha256",
        }
        for name, (digest, size) in _frozen_hashes.items()
    }
    _evaluation_source = eval_preflight.source_info(evaluation_root, manual_sha=None)
    unified_provenance = {}
    for _name, _meta in unified_metadata.items():
        _paths = ["experiments/results/" + path for path in unified_artifact_paths[_name]]
        _artifacts = [{"path": path, **unified_expected_artifacts[path]} for path in _paths]
        if _name == "B1_Gemini":
            _sessions = history_b1_gemini["sessions"]
        elif _name == "B1_Qwen":
            _sessions = [{"source": history_b1_qwen.get("source"), "environment": history_b1_qwen.get("environment")}]
        else:
            _sessions = history_b2_reference["backbones"][_meta["provider"]]["sessions"]
        unified_require(len(_sessions) == resource_history_sessions[_name]["session_count"], "Session count mismatch")
        unified_provenance[_name] = {
            "artifacts": _artifacts, "historical_sessions": _sessions,
            "evaluation_source": _evaluation_source, "evaluation_mode": "historical_offline_replay",
            "new_inference_calls": 0, "new_retrieval_calls": 0,
        }
        print(_name, "| artifacts:", len(_artifacts), "| sessions:", len(_sessions))
    return unified_expected_artifacts, unified_provenance


@app.cell
def _(unified_require, reporting, history_pilot_gold, historical_dataset_fingerprints, unified_prompt_fingerprints, unified_metadata, unified_provenance, historical_classification, b2_retrieval_scopes, b2_citation_summaries, b2_diagnostic_summaries, resource_history_summaries, resource_history_latency, resource_history_sessions, resource_history_reliability):
    # U6 — Assemble reports
    unified_reports = {}
    for _name, _metadata in unified_metadata.items():
        _applicable = _metadata["method"] == "B2"
        _latency = {
            (field, scope): summary for (experiment, field, scope), summary in resource_history_latency.items()
            if experiment == _name
        }
        _limitations = ["development_pilot_only", "same_30_claims_across_experiments", "not_a_matched_formal_benchmark"]
        if _applicable:
            _retrieval = {"applicable": True, "reason": None, "retrieval_depth": _metadata["retrieval_depth"], "metrics": b2_retrieval_scopes[_name]}
            _citation = {"applicable": True, "reason": None, "metrics": b2_citation_summaries[_name]}
            _diagnostics = {"applicable": True, "reason": None, "metrics": b2_diagnostic_summaries[_name]}
            _limitations.extend(["source_hit_is_not_evidence_sufficiency", "citation_validity_is_not_semantic_grounding", "single_ranking_evaluation_only"])
        else:
            _retrieval = {"applicable": False, "reason": "method_has_no_retrieval", "retrieval_depth": None, "metrics": None}
            _citation = {"applicable": False, "reason": "method_has_no_evidence_citations", "metrics": None}
            _diagnostics = {"applicable": False, "reason": "method_has_no_retrieval", "metrics": None}
            _limitations.extend(["retrieval_not_applicable", "call_counts_derived_from_method_contract", "pipeline_latency_not_recorded"])
        if resource_history_summaries[_name]["total_tokens"]["missing_count"] > 0:
            _limitations.append("incomplete_token_observations")
        if resource_history_reliability[_name]["unresolved_attempted"] > 0:
            _limitations.append("unresolved_inference_records")
        if resource_history_sessions[_name]["batch_seconds"]["missing_count"] > 0:
            _limitations.append("incomplete_session_batch_observations")
        unified_reports[_name] = reporting.build_evaluation_report(
            metadata=_metadata, workload_ids=history_pilot_gold["record_id"].tolist(),
            fingerprint_references={
                "dataset_fingerprints": historical_dataset_fingerprints[_metadata["method"]],
                "pilot_fingerprint": historical_dataset_fingerprints["pilot"],
                "prompt_sha256": unified_prompt_fingerprints[_name],
            },
            classification=historical_classification[_name], retrieval=_retrieval,
            citation=_citation, diagnostics=_diagnostics,
            attempt_level=resource_history_summaries[_name], latency_distribution=_latency,
            session_level=resource_history_sessions[_name], reliability=resource_history_reliability[_name],
            provenance=unified_provenance[_name], limitations=_limitations,
        )
    for _name, _report in unified_reports.items():
        print(_name, "| sections:", len(_report), "| retrieval:", _report["retrieval"]["applicable"],
              "| valid predictions:", _report["reliability"]["final_valid_predictions"])
    unified_require(len(unified_reports) == 4, 'Unified evaluation check failed in U6')
    print("\nUnified reports constructed:", len(unified_reports))
    return (unified_reports,)


@app.cell
def _(
    reporting, unified_reports, history_pilot_gold, historical_selected, historical_attempts,
    resource_history_selected, unified_require, pd,
):
    # U7 - Cross-evaluator consistency and record-level selection identity
    _workload = history_pilot_gold["record_id"].tolist()
    _fields = ("record_id", "attempt_index", "status", "predicted_verdict", "valid")
    for _name, _report in unified_reports.items():
        reporting.validate_evaluation_report(_report, workload_ids=_workload)
        _selected = historical_selected[_name]
        _raw = historical_attempts[_name]
        _indices = set()
        for _row in _selected.itertuples(index=False):
            _index = _row.attempt_index
            unified_require(0 < _index <= len(_raw) and _index not in _indices, "Invalid selected attempt index")
            _indices.add(_index)
            _attempt = _raw[_index - 1]
            unified_require(
                (_attempt["record_id"], _attempt["status"], _attempt.get("predicted_verdict"))
                == (_row.record_id, _row.status, None if pd.isna(_row.predicted_verdict) else _row.predicted_verdict),
                "Selected attempt differs from the frozen raw row",
            )
        pd.testing.assert_frame_equal(
            _selected[list(_fields)].reset_index(drop=True),
            resource_history_selected[_name][list(_fields)].reset_index(drop=True),
            check_exact=True, check_dtype=False,
        )
        print(f"{_name}: CONSISTENT")
    unified_consistency_passed = True
    return (unified_consistency_passed,)


@app.cell
def _(reporting, unified_reports, evaluation_root, unified_expected_artifacts, unified_require, history_b2_reference):
    # U8 - Verify frozen raw file hashes and the separately published B2 JSON hashes
    _references = {}
    _reference_count = 0
    for _report in unified_reports.values():
        for _artifact in _report["provenance"]["artifacts"]:
            _path = _artifact["path"]
            unified_require(_path not in _references or _references[_path] == _artifact, "Conflicting artifact references")
            _references[_path] = _artifact
            _reference_count += 1
    _verified = reporting.verify_artifact_integrity(
        evaluation_root, "experiments/results", list(_references.values()), unified_expected_artifacts,
    )
    unified_require(_reference_count == 10 and len(_verified) == 9, "Historical artifact count mismatch")
    _canonical_hashes = {
        "experiments/results/b2/" + item["artifact"]["filename"]: item["artifact"]["canonical_sha256"]
        for item in history_b2_reference["backbones"].values()
    }
    _canonical_hashes["experiments/results/b2/b2_dev_pilot_evaluation_20261213T130312839572Z.json"] = (
        "0331f7bba34e521ffc6961d73d0f3d8fe8ea30b27170a260ebe28e509c268159"
    )
    _canonical = {
        path: {"sha256": digest, "hash_kind": "canonical_json_sha256"} for path, digest in _canonical_hashes.items()
    }
    reporting.verify_artifact_integrity(
        evaluation_root, "experiments/results/b2", [{"path": path, **ref} for path, ref in _canonical.items()], _canonical,
    )
    unified_integrity_passed = True
    print(f"Artifact integrity verified for {len(_verified)} unique files and {len(_canonical)} canonical digests")
    return (unified_integrity_passed,)


@app.cell
def _(unified_require, unified_reports, reporting):
    # U9 — Negative validation tests
    from copy import deepcopy as _report_copy

    unified_invalid_cases = {}
    _bad = _report_copy(unified_reports["B2_Gemini"])
    _bad["classification"]["valid_predictions"] = 29
    unified_invalid_cases["classification_mismatch"] = _bad
    _bad = _report_copy(unified_reports["B2_Gemini"])
    _bad["resources"]["attempt_level"]["total_tokens"]["missing_count"] = 0
    unified_invalid_cases["resource_accounting_mismatch"] = _bad
    _bad = _report_copy(unified_reports["B1_Gemini"])
    _bad["retrieval"]["metrics"] = {"hit@5": 0.0}
    unified_invalid_cases["invalid_metric_applicability"] = _bad
    _bad = _report_copy(unified_reports["B2_Qwen"])
    _bad["diagnostics"]["metrics"]["group_counts"]["hit_correct"] += 1
    unified_invalid_cases["diagnostic_population_mismatch"] = _bad
    unified_negative_results = {}
    for _case, _invalid in unified_invalid_cases.items():
        try:
            reporting.validate_evaluation_report(_invalid)
        except (ValueError, TypeError):
            unified_negative_results[_case] = True
            print(f"{_case}: CORRECTLY REJECTED")
        else:
            unified_negative_results[_case] = False
            print(f"{_case}: INCORRECTLY ACCEPTED")
    unified_require(all(unified_negative_results.values()), 'Unified evaluation check failed in U9')
    unified_negative_checks_passed = True
    print("\nNegative Validation Tests: PASS")
    return (unified_negative_checks_passed,)


@app.cell
def _(pd, reporting):
    # U10 - JSON normalization
    import numpy as unified_np

    unified_normalization_demo = {
        "count": unified_np.int64(30), "accuracy": unified_np.float64(0.75),
        "applicable": unified_np.bool_(True), "missing": None, "pandas_missing": pd.NA,
        "labels": ("SUPPORTED", "REFUTED", "NEI"),
        "confusion_matrix": unified_np.array([[8, 1, 1], [2, 7, 1], [1, 2, 7]]),
    }
    unified_normalized_demo = reporting.normalize_json_value(unified_normalization_demo)
    for _key, _value in unified_normalized_demo.items():
        print(_key, "| value:", _value, "| type:", type(_value).__name__)


@app.cell
def _(unified_require, reporting):
    # U11 - Deterministic serialization
    _a = {"accuracy": 0.75, "planned": 30}
    _b = {"planned": 30, "accuracy": 0.75}
    unified_require(reporting.serialize_evaluation_report(_a) == reporting.serialize_evaluation_report(_b), 'Unified evaluation check failed in U11')
    unified_require(reporting.fingerprint_evaluation_report(_a) == reporting.fingerprint_evaluation_report(_b), 'Unified evaluation check failed in U11')
    print("Deterministic JSON:", reporting.serialize_evaluation_report(_a).decode("utf-8"))


@app.cell
def _(unified_require, unified_reports, unified_consistency_passed, unified_integrity_passed, unified_negative_checks_passed, reporting):
    # U12 — Serialize reports
    unified_require(unified_consistency_passed and unified_integrity_passed and unified_negative_checks_passed, 'Unified evaluation check failed in U12')
    unified_serialized_reports = {}
    unified_report_manifest = {}
    for _name, _report in unified_reports.items():
        _normalized = reporting.normalize_json_value(_report)
        reporting.validate_evaluation_report(_normalized)
        _serialized = reporting.serialize_evaluation_report(_normalized)
        _fingerprint = reporting.fingerprint_evaluation_report(_normalized)
        unified_serialized_reports[_name] = _serialized
        unified_report_manifest[_name] = {"schema_version": _report["schema_version"], "sha256": _fingerprint,
                                         "size_bytes": len(_serialized), "hash_kind": "canonical_json_sha256"}
        print(_name, "| bytes:", len(_serialized), "| SHA-256:", _fingerprint)
    unified_require(len(unified_serialized_reports) == len(unified_report_manifest) == 4, 'Unified evaluation check failed in U12')
    unified_require(len({item['sha256'] for item in unified_report_manifest.values()}) == 4, 'Unified evaluation check failed in U12')
    print("\nUnified Report Serialization: PASS")
    return unified_report_manifest, unified_serialized_reports


@app.cell
def _(unified_require, unified_serialized_reports, unified_reports, reporting, unified_report_manifest):
    # U13 — JSON round-trip
    import json as _roundtrip_json

    unified_roundtrip_reports = {}
    for _name, _serialized in unified_serialized_reports.items():
        _restored = _roundtrip_json.loads(_serialized)
        unified_require(_restored == reporting.normalize_json_value(unified_reports[_name]), 'Unified evaluation check failed in U13')
        reporting.validate_evaluation_report(_restored)
        _reserialized = reporting.serialize_evaluation_report(_restored)
        unified_require(_reserialized == _serialized, 'Unified evaluation check failed in U13')
        unified_require(reporting.fingerprint_evaluation_report(_restored) == unified_report_manifest[_name]['sha256'], 'Unified evaluation check failed in U13')
        unified_roundtrip_reports[_name] = _restored
        print(f"{_name}: ROUND-TRIP MATCH")
    unified_roundtrip_passed = True
    print("\nJSON Round-trip Validation: PASS")
    return unified_roundtrip_passed, unified_roundtrip_reports


@app.cell
def _(unified_require, reporting):
    # U14 — Serialization negative tests
    unified_invalid_json_cases = {
        "nan_value": {"accuracy": float("nan")},
        "positive_infinity": {"latency": float("inf")},
        "negative_infinity": {"latency": float("-inf")},
        "tuple_key": {("B2_Gemini", "latency"): 0.75},
        "unsupported_set": {"labels": {"SUPPORTED", "NEI"}},
    }
    unified_serialization_test_results = {}
    for _case, _invalid in unified_invalid_json_cases.items():
        try:
            reporting.serialize_evaluation_report(_invalid)
        except (TypeError, ValueError):
            unified_serialization_test_results[_case] = True
            print(f"{_case}: CORRECTLY REJECTED")
        else:
            unified_serialization_test_results[_case] = False
            print(f"{_case}: INCORRECTLY ACCEPTED")
    unified_require(all(unified_serialization_test_results.values()), 'Unified evaluation check failed in U14')
    unified_serialization_checks_passed = True
    print("\nSerialization Negative Tests: PASS")
    return (unified_serialization_checks_passed,)


@app.cell
def _(unified_require, classification_equivalence_passed, retrieval_equivalence_passed, resource_equivalence_passed, unified_consistency_passed, unified_integrity_passed, unified_negative_checks_passed, unified_roundtrip_passed, unified_serialization_checks_passed, unified_roundtrip_reports):
    # U15 — Unified historical reproduction gate
    unified_verification_gates = {
        "classification_reproduction": classification_equivalence_passed,
        "retrieval_reproduction": retrieval_equivalence_passed,
        "resource_reproduction": resource_equivalence_passed,
        "report_consistency": unified_consistency_passed,
        "historical_artifact_integrity": unified_integrity_passed,
        "negative_validation_tests": unified_negative_checks_passed,
        "json_roundtrip": unified_roundtrip_passed,
        "negative_serialization_tests": unified_serialization_checks_passed,
    }
    for _gate, _passed in unified_verification_gates.items():
        print(_gate, ":", "PASS" if _passed else "FAIL")
    unified_require(all(unified_verification_gates.values()), 'Unified evaluation check failed in U15')
    for _key, _expected in (("planned", 120), ("total_attempts", 123), ("final_valid_predictions", 119), ("final_correct", 76)):
        unified_require(sum(report['reliability'][_key] for report in unified_roundtrip_reports.values()) == _expected, 'Unified evaluation check failed in U15')
    _expected_runs = {
        "B1_Gemini": (31, 30, 18, 1, .5786561264822135, 7553, 1, 0, 31, None),
        "B1_Qwen": (30, 29, 13, 1, .4440422322775264, 8186, 0, 0, 30, None),
        "B2_Gemini": (32, 30, 22, 2, .7111111111111111, 21805, 2, 32, 32, 21/24),
        "B2_Qwen": (30, 30, 23, 0, .7576913297737096, 21638, 0, 30, 30, 18/22),
    }
    from math import isclose as _unified_isclose

    def _rate(actual, expected):
        unified_require(_unified_isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), "Historical rate mismatch")

    unified_require(unified_roundtrip_reports.keys() == _expected_runs.keys(), 'Unified evaluation check failed in U15')
    for _name, (_attempts, _valid, _correct, _failed, _f1, _tokens, _missing, _retrieval, _generation, _source) in _expected_runs.items():
        _report = unified_roundtrip_reports[_name]
        _class = _report["classification"]
        _reliability = _report["reliability"]
        _resources = _report["resources"]["attempt_level"]
        unified_require((_class['planned'], _reliability['total_attempts'], _class['valid_predictions'], _class['correct_predictions'], _reliability['failed_attempts']) == (30, _attempts, _valid, _correct, _failed), 'Unified evaluation check failed in U15')
        _rate(_class["valid_only_accuracy"], _correct / _valid)
        _rate(_class["correct_over_planned"], _correct / 30)
        _rate(_class["valid_only_macro_f1"], _f1)
        unified_require((_resources['total_tokens']['recorded_total'], _resources['total_tokens']['missing_count'], _resources['retrieval_calls']['recorded_total'], _resources['generation_calls']['recorded_total']) == (_tokens, _missing, _retrieval, _generation), 'Unified evaluation check failed in U15')
        if _source is None:
            unified_require(_resources['pipeline_seconds']['recorded_total'] is None, 'Unified evaluation check failed in U15')
            unified_require(all(not _report[section]['applicable'] for section in ('retrieval', 'citation', 'diagnostics')), 'Unified evaluation check failed in U15')
        else:
            _rate(_report["retrieval"]["metrics"]["all_dev"]["hit@5"], 29/30)
            _rate(_report["retrieval"]["metrics"]["all_dev"]["mrr@5"], 5/6)
            _rate(_report["citation"]["metrics"]["citation_valid_rate"], 1)
            _rate(_report["citation"]["metrics"]["source_citation_hit_rate"], _source)
            _rate(_report["diagnostics"]["metrics"]["conditional_accuracy"]["hit"]["accuracy"], 22/29)

    for _key, _count in (("failed_attempts", 4), ("recovered_records", 3), ("unresolved_attempted", 1)):
        unified_require(sum(report['reliability'][_key] for report in unified_roundtrip_reports.values()) == _count, 'Unified evaluation check failed in U15')
    unified_require(sum(len(report['provenance']['historical_sessions']) for report in unified_roundtrip_reports.values()) == 7, 'Unified evaluation check failed in U15')
    unified_require(len({entry['path'] for report in unified_roundtrip_reports.values() for entry in report['provenance']['artifacts']}) == 9, 'Unified evaluation check failed in U15')
    _models = {name: report["metadata"]["model_configuration"] for name, report in unified_roundtrip_reports.items()}
    unified_require(_models['B1_Gemini']['temperature'] == 1, 'Unified evaluation check failed in U15')
    unified_require('temperature' not in _models['B2_Gemini'], 'Unified evaluation check failed in U15')
    unified_require(_models['B1_Qwen']['max_new_tokens'] == 256, 'Unified evaluation check failed in U15')
    unified_require(_models['B2_Qwen']['max_new_tokens'] == 512, 'Unified evaluation check failed in U15')
    unified_equivalence_passed = True
    print("\nUnified Historical Reproduction: PASS")
    return (unified_equivalence_passed,)


@app.cell
def _(evaluation_root):
    # M1 — Matched baseline preflight
    import json as matched_json
    matched_report_dir = evaluation_root / "experiments/results/evaluation/historical_dev_pilot_v1"
    matched_manifest = matched_json.loads((matched_report_dir / "manifest.json").read_bytes())
    matched_history_reports = {name: matched_json.loads((matched_report_dir / entry["filename"]).read_bytes()) for name, entry in matched_manifest["reports"].items()}
    for _name, _report in matched_history_reports.items():
        print(_name, "| schema:", _report["schema_version"], "| samples:", _report["metadata"]["planned_samples"], "| status:", _report["metadata"]["result_status"])
    assert len(matched_history_reports) == 4
    print("Frozen Reports Loaded: PASS")
    return (matched_history_reports,)


@app.cell
def _(matched_history_reports, pd):
    # M2 — Matched baseline preflight
    def compare_model_configurations(left, right):
        return pd.DataFrame([{"parameter": key, "b1": left.get(key, "<OMITTED>"), "b2": right.get(key, "<OMITTED>"), "matched": (key in left) == (key in right) and left.get(key) == right.get(key)} for key in sorted(set(left) | set(right))])
    matched_configuration_diffs = {}
    for _provider in ("Gemini", "Qwen"):
        _diff = compare_model_configurations(matched_history_reports[f"B1_{_provider}"]["metadata"]["model_configuration"], matched_history_reports[f"B2_{_provider}"]["metadata"]["model_configuration"])
        matched_configuration_diffs[_provider] = _diff
        print(_provider.upper())
        print(_diff.loc[~_diff["matched"]].to_string(index=False))
    return (matched_configuration_diffs,)


@app.cell
def _(matched_history_reports, matched_configuration_diffs, pd):
    # M3 — Matched baseline preflight
    matched_readiness_rows = []
    for _provider in ("Gemini", "Qwen"):
        _b1 = matched_history_reports[f"B1_{_provider}"]["metadata"]
        _b2 = matched_history_reports[f"B2_{_provider}"]["metadata"]
        _row = {"provider": _provider, "same_dataset": _b1["dataset_id"] == _b2["dataset_id"], "same_dataset_revision": _b1["dataset_revision"] == _b2["dataset_revision"], "same_split": _b1["split"] == _b2["split"], "same_workload": _b1["pilot_record_ids"] == _b2["pilot_record_ids"], "same_pilot_fingerprint": _b1["pilot_fingerprint"] == _b2["pilot_fingerprint"], "same_model_configuration": bool(matched_configuration_diffs[_provider]["matched"].all())}
        _row["recorded_configuration_matched"] = all(v for k, v in _row.items() if k != "provider")
        matched_readiness_rows.append(_row)
    matched_readiness_frame = pd.DataFrame(matched_readiness_rows)
    print(matched_readiness_frame.T.to_string(header=False))


@app.cell
def _(matched_history_reports):
    # M4 — Matched baseline preflight
    matched_shared_configs = {provider: matched_history_reports[f"B2_{provider}"]["metadata"]["model_configuration"] for provider in ("Gemini", "Qwen")}
    for _provider, _config in matched_shared_configs.items():
        print(_provider.upper())
        print(_config)
    return (matched_shared_configs,)


@app.cell
def _(evaluation_root, matched_history_reports):
    # M5 ? Load the existing frozen protocol.
    from verification import matched_protocol as matched_checks

    matched_protocol_path = evaluation_root / matched_checks.PROTOCOL_PATH
    matched_complete_protocol = matched_checks.load_protocol(matched_protocol_path)
    matched_reference_metadata = matched_history_reports["B2_Qwen"]["metadata"]
    print("Frozen protocol:", matched_complete_protocol["experiment_id"])
    return matched_checks, matched_complete_protocol, matched_protocol_path, matched_reference_metadata

@app.cell
def _(matched_complete_protocol, pd):
    # M6 — Matched baseline preflight
    matched_experiment_matrix = pd.DataFrame([{"experiment": f"{method}_{provider}", "provider": provider, "method": method, "planned_samples": matched_complete_protocol["planned_samples"], "retrieval_enabled": cfg["retrieval_enabled"], "retrieval_top_k": cfg["retrieval_top_k"], "planned_generation_calls": matched_complete_protocol["planned_samples"], "planned_retrieval_calls": matched_complete_protocol["planned_samples"] if cfg["retrieval_enabled"] else 0} for provider in matched_complete_protocol["backbones"] for method, cfg in matched_complete_protocol["methods"].items()])
    print(matched_experiment_matrix.to_string(index=False))
    for _field in ("planned_samples", "planned_generation_calls", "planned_retrieval_calls"):
        print(_field, ":", matched_experiment_matrix[_field].sum())
    return (matched_experiment_matrix,)


@app.cell
def _(matched_complete_protocol, matched_experiment_matrix):
    # M7 ? Check the frozen workload and failure policy.
    _ids = matched_complete_protocol["pilot_record_ids"]
    assert matched_complete_protocol["split"] == "dev"
    assert len(_ids) == len(set(_ids)) == matched_complete_protocol["planned_samples"]
    assert len(matched_experiment_matrix) == 4
    assert matched_experiment_matrix["planned_generation_calls"].sum() == 120
    assert matched_experiment_matrix["planned_retrieval_calls"].sum() == 60
    assert not matched_complete_protocol["execution_policy"]["automatic_retry"]
    assert not matched_complete_protocol["execution_policy"]["failure_is_nei"]
    print("Matched workload: PASS")

@app.cell
def _(matched_checks, matched_complete_protocol):
    # M8 ? Construct the same lazy clients as the execution entrypoint.
    matched_clients = {
        provider: matched_checks.configured_client(matched_complete_protocol, provider)
        for provider in matched_complete_protocol["backbones"]
    }
    for _provider, _client in matched_clients.items():
        print(_provider, "| client:", type(_client).__name__)
    return (matched_clients,)

@app.cell
def _(matched_clients, matched_complete_protocol):
    # M9 — Matched baseline preflight
    matched_runtime_configs = {provider: client.configuration() for provider, client in matched_clients.items()}
    for _provider, _actual in matched_runtime_configs.items():
        assert _actual == matched_complete_protocol["backbones"][_provider]
        print(_provider, "| configuration equivalence: PASS")
    matched_client_configuration_passed = True
    print("Client Configuration Gate: PASS")
    return (matched_client_configuration_passed,)


@app.cell
def _(matched_history_reports, evaluation_root):
    # M10 — Matched baseline preflight
    assert evaluation_root.is_dir()
    from verification import direct_llm as matched_direct_llm, naive_rag as matched_naive_rag
    matched_method_identities = {"B1": {"prompt_version": matched_direct_llm.B1_PROMPT_VERSION, "prompt_sha256": matched_direct_llm.prompt_fingerprint()}, "B2": {"prompt_version": matched_naive_rag.B2_PROMPT_VERSION, "prompt_sha256": matched_naive_rag.prompt_fingerprint()}}
    for _method, _identity in matched_method_identities.items():
        print(_method, "| version:", _identity["prompt_version"])
        print("SHA-256:", _identity["prompt_sha256"])
        for _provider in ("Gemini", "Qwen"):
            assert _identity["prompt_sha256"] == matched_history_reports[f"{_method}_{_provider}"]["metadata"]["prompt_sha256"]
        print("Historical prompt equivalence: PASS")
    assert matched_naive_rag.B2_TOP_K == 5
    print("Method Identity Gate: PASS")
    return (matched_method_identities,)


@app.cell
def _(matched_complete_protocol, matched_method_identities, matched_reference_metadata, matched_shared_configs):
    # M11 ? Compare the frozen protocol with the historical references.
    assert matched_complete_protocol["backbones"] == matched_shared_configs
    for _key in (
        "dataset_id", "dataset_revision", "dataset_fingerprints", "pilot_fingerprint",
        "pilot_record_ids", "retrieval_configuration", "split", "planned_samples",
    ):
        assert matched_complete_protocol[_key] == matched_reference_metadata[_key], _key
    for _method, _identity in matched_method_identities.items():
        assert all(matched_complete_protocol["methods"][_method][k] == v for k, v in _identity.items())
    matched_history_verified = True
    print("Historical references: PASS")
    return (matched_history_verified,)

@app.cell
def _(matched_checks, matched_client_configuration_passed, matched_complete_protocol, matched_history_verified):
    # M12 ? Verify the canonical encoding and runtime prompt identities.
    assert matched_client_configuration_passed and matched_history_verified
    matched_checks.validate_protocol(matched_complete_protocol)
    matched_complete_protocol_bytes = matched_checks.canonical_bytes(matched_complete_protocol)
    matched_complete_protocol_sha256 = matched_checks.sha256(matched_complete_protocol_bytes)
    print("Frozen protocol SHA-256:", matched_complete_protocol_sha256)
    return matched_complete_protocol_bytes, matched_complete_protocol_sha256

@app.cell
def _(history_dataset, matched_checks, matched_complete_protocol):
    # M13 ? Fingerprint the loaded data and inspect the real BM25 index.
    matched_dev_inputs, matched_dev_gold, matched_retrieval_documents = matched_checks.verify_dataset(
        matched_complete_protocol, history_dataset,
    )
    matched_retriever = matched_checks.build_verified_retriever(
        matched_retrieval_documents, matched_complete_protocol,
    )
    matched_dataset_verified = True
    print("Actual dataset and BM25 configuration: PASS")
    return matched_dataset_verified, matched_dev_inputs, matched_dev_gold, matched_retrieval_documents, matched_retriever

@app.cell
def _(matched_checks, matched_complete_protocol, matched_dataset_verified, matched_dev_gold, matched_dev_inputs):
    # M14 ? Verify the ordered pilot and keep gold separate.
    assert matched_dataset_verified
    matched_pilot_ids = matched_complete_protocol["pilot_record_ids"]
    matched_pilot_inputs = matched_checks.select_pilot(matched_dev_inputs, matched_complete_protocol)
    matched_pilot_gold = matched_checks.select_pilot(matched_dev_gold, matched_complete_protocol)
    matched_checks.verify_pilot(matched_pilot_inputs, matched_complete_protocol)
    assert tuple(matched_pilot_gold.columns) == matched_checks.GOLD_COLUMNS
    print(matched_pilot_gold["verdict"].value_counts())
    matched_pilot_inputs_verified = True
    return matched_pilot_ids, matched_pilot_inputs, matched_pilot_gold, matched_pilot_inputs_verified

@app.cell
def _(matched_checks, matched_complete_protocol, matched_pilot_ids, matched_pilot_inputs_verified, pd):
    # M15 ? Preview the same schedule the runner uses.
    assert matched_pilot_inputs_verified
    matched_schedule_frame = pd.DataFrame(matched_checks.execution_schedule(matched_complete_protocol))
    assert len(matched_schedule_frame) == 120
    assert not matched_schedule_frame.duplicated(subset=["provider", "method", "record_id"]).any()
    assert set(matched_schedule_frame["record_id"]) == set(matched_pilot_ids)
    assert matched_schedule_frame.groupby(["provider", "method"]).size().eq(30).all()
    print(matched_schedule_frame.head(8).to_string(index=False))
    matched_schedule_verified = True
    return matched_schedule_frame, matched_schedule_verified

@app.cell
def _(matched_checks, matched_complete_protocol_bytes, matched_complete_protocol_sha256, matched_protocol_path, matched_schedule_verified):
    # M16 ? Read back and verify the frozen artifact.
    assert matched_schedule_verified
    _saved = matched_protocol_path.read_bytes()
    assert _saved == matched_complete_protocol_bytes
    assert len(_saved) == matched_checks.PROTOCOL_SIZE
    assert matched_checks.sha256(_saved) == matched_complete_protocol_sha256 == matched_checks.PROTOCOL_SHA256
    matched_protocol_frozen = True
    print("Protocol Freeze: PASS", matched_protocol_path, len(_saved), matched_complete_protocol_sha256)
    return (matched_protocol_frozen,)


@app.cell
def _(evaluation_root, matched_complete_protocol, matched_protocol_frozen):
    # M17 - Review recorded execution source, runtime and verified artifacts.
    # Functional offline integration of supplied Molab evidence; no exact cell export supplied.
    from evaluation import matched as matched_evaluation

    assert matched_protocol_frozen
    matched_artifact_refs = matched_evaluation.artifact_references(evaluation_root)
    matched_terminal_events, matched_recorded_sessions = matched_evaluation.read_complete_journal(
        (evaluation_root / matched_evaluation.ARTIFACT_DIR / "execution.jsonl").read_bytes(),
        matched_complete_protocol,
    )
    for _provider, _session in matched_recorded_sessions.items():
        print(_provider, _session["metadata"]["source"]["sha"])
        print(_session["metadata"]["environment"])
    return matched_evaluation, matched_terminal_events, matched_recorded_sessions


@app.cell
def _(matched_terminal_events, pd):
    # M18 - Inspect the completed controlled Qwen run from its recorded events.
    matched_qwen_events = [
        event for event in matched_terminal_events if event["provider"] == "Qwen"
    ]
    assert len(matched_qwen_events) == 60
    print(pd.DataFrame([
        {"method": event["method"], "status": event["result"]["status"]}
        for event in matched_qwen_events
    ]).value_counts())
    return (matched_qwen_events,)


@app.cell
def _(matched_qwen_events, matched_recorded_sessions):
    # M19 - Audit Qwen output before reviewing Gemini.
    assert sum(event["result"]["status"] == "ok" for event in matched_qwen_events) == 59
    print("Qwen load seconds:", matched_recorded_sessions["Qwen"]["metadata"]["model_loading_seconds"])
    print("Qwen journal audit: PASS")


@app.cell
def _(matched_terminal_events, pd):
    # M20 - Review the completed Gemini run, retaining all API failures.
    matched_gemini_events = [event for event in matched_terminal_events if event["provider"] == "Gemini"]
    assert len(matched_gemini_events) == 60
    print(pd.DataFrame([
        {"status": event["result"]["status"], "error_code": event["result"]["error_code"]}
        for event in matched_gemini_events
    ]).value_counts(dropna=False))
    return


@app.cell
def _(evaluation_root, matched_complete_protocol, matched_evaluation, matched_pilot_gold, matched_pilot_inputs_verified, pd):
    # M21.1 - Recompute classification and paired results using verified gold.
    assert matched_pilot_inputs_verified
    matched_replayed_reports, matched_replayed_manifest = matched_evaluation.replay_matched(
        evaluation_root, matched_complete_protocol, matched_pilot_gold,
    )
    print(pd.DataFrame({
        name: {key: report["classification"][key] for key in (
            "planned", "valid_predictions", "correct_predictions", "correct_over_planned",
            "valid_only_accuracy", "valid_only_macro_f1",
        )}
        for name, report in matched_replayed_reports.items()
    }).T)
    print(matched_replayed_manifest["paired_correctness"])
    return matched_replayed_reports, matched_replayed_manifest


@app.cell
def _(evaluation_root, matched_evaluation, matched_replayed_manifest, matched_replayed_reports):
    # M21.2/3 - Shared report equivalence and read-only manifest verification.
    matched_evaluation.freeze_manifest(
        evaluation_root / matched_evaluation.ARTIFACT_DIR / "manifest.json",
        matched_replayed_manifest,
    )
    assert len(matched_replayed_reports) == 4
    matched_evaluation_equivalence_passed = True
    print("Matched reports and manifest: PASS")
    return (matched_evaluation_equivalence_passed,)


if __name__ == "__main__":
    app.run()
