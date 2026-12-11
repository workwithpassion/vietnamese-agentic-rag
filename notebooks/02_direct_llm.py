# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["datasets", "huggingface-hub==2.7.0", "marimo", "pandas"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Phase 1.6.1 — Dataset Loader & Evaluation Records

    Prepare ViWikiFC for Vietnamese fact verification (D-CCAR).
    The notebook loads the pinned revision, builds a train-only corpus, and
    separates claims from gold labels and evidence mappings. Record IDs are for
    joining results during evaluation. Only the claim belongs in a future direct
    LLM prompt.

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
    return ACTIVE_SPLIT, EXPECTED_SOURCE_COUNTS, EXPECTED_SPLIT_SIZES, mo, viwikifc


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
    return (phase_1_6_1_summary,)


if __name__ == "__main__":
    app.run()
