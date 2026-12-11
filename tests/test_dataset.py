"""Offline checks with small ViWikiFC-shaped splits."""

from unittest.mock import patch

import pandas as pd
import pytest
from datasets import Dataset, DatasetDict

from evaluation.dataset import (
    build_evaluation_manifest,
    build_retrieval_documents,
    build_sentence_corpus,
    load_viwikifc,
    prepare_records,
    split_evaluation_records,
)


@pytest.fixture
def raw_dataset():
    def make_split(rows):
        columns = ["pairID", "claim", "gold_label", "evidence", "sentenceID"]
        return Dataset.from_dict(dict(zip(columns, zip(*rows), strict=True)))

    return DatasetDict({
        "train": make_split([
            ("repeat", "Train 1", "Supports", "Bằng chứng B", "s3"),
            ("repeat", "Train 2", "Supports", "Bằng chứng A", "s2"),
            ("pair3", "Train 3", "Refutes", "Bằng chứng B", "s1"),
            ("pair4", "Train 4", "Not_Enough_Information", "Bằng chứng B", "s3"),
            ("pair5", "Train 5", "Supports", "Bằng chứng A ", "s4"),
        ]),
        "dev": make_split([
            ("repeat", "Dev 1", "Refutes", "Bằng chứng A", "dev-id"),
            ("pair6", "Dev 2", "Not_Enough_Information", "Bằng chứng A  ", "s2"),
        ]),
        "test": make_split([
            ("pair7", "Test 1", "Supports", "Bằng chứng B", "test-id"),
            ("pair8", "Test 2", "Refutes", "Chỉ có trong test", "test-only"),
        ]),
    })


def test_loader_passes_exact_pinned_revision(raw_dataset):
    with patch("evaluation.dataset.load_dataset", return_value=raw_dataset) as loader:
        assert load_viwikifc() is raw_dataset
    loader.assert_called_once_with(
        "High-Will/ViWikiFC",
        revision="0089cbaac1a58458893b11c5cc067c4a37843f8c",
    )


def test_prepare_records_preserves_rows_and_normalizes_labels(raw_dataset):
    records = prepare_records(raw_dataset)
    assert records["record_id"].is_unique
    assert records["record_id"].tolist() == [
        "train:0", "train:1", "train:2", "train:3", "train:4",
        "dev:0", "dev:1", "test:0", "test:1",
    ]
    assert records["verdict"].tolist() == [
        "SUPPORTED", "SUPPORTED", "REFUTED", "NEI", "SUPPORTED",
        "REFUTED", "NEI", "SUPPORTED", "REFUTED",
    ]
    for split, dataset in raw_dataset.items():
        original = dataset.to_pandas()
        actual = records.loc[records["split"].eq(split), original.columns]
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), original)
    assert records.loc[records["pairID"].eq("repeat"), "record_id"].tolist() == [
        "train:0", "train:1", "dev:0",
    ]


@pytest.mark.parametrize("label", ["Unrecognized", None])
def test_prepare_records_rejects_unknown_label(raw_dataset, label):
    raw_dataset["dev"] = Dataset.from_dict({"gold_label": [label]})
    with pytest.raises(ValueError, match="Unknown gold label in dev"):
        prepare_records(raw_dataset)


def test_corpus_is_train_only_sorted_and_deduplicated_with_provenance(raw_dataset):
    records = prepare_records(raw_dataset)
    corpus = build_sentence_corpus(records)
    assert corpus.to_dict("records") == [
        {"document_id": "S0001", "text": "Bằng chứng A", "source_sentence_ids": ["s2"]},
        {"document_id": "S0002", "text": "Bằng chứng A ", "source_sentence_ids": ["s4"]},
        {"document_id": "S0003", "text": "Bằng chứng B", "source_sentence_ids": ["s1", "s3"]},
    ]
    pd.testing.assert_frame_equal(corpus, build_sentence_corpus(records.iloc[::-1]))
    documents = build_retrieval_documents(corpus)
    assert documents.columns.tolist() == ["document_id", "text"]
    assert documents.to_dict("records") == [
        {"document_id": "S0001", "text": "Bằng chứng A"},
        {"document_id": "S0002", "text": "Bằng chứng A "},
        {"document_id": "S0003", "text": "Bằng chứng B"},
    ]


def test_manifest_keeps_all_evaluation_rows_and_exact_text_misses(raw_dataset):
    records = prepare_records(raw_dataset)
    manifest = build_evaluation_manifest(records, build_sentence_corpus(records))
    assert manifest["record_id"].tolist() == ["dev:0", "dev:1", "test:0", "test:1"]
    assert manifest["split"].tolist() == ["dev", "dev", "test", "test"]
    assert manifest["source_document_id"].dropna().to_dict() == {0: "S0001", 2: "S0003"}
    assert manifest["source_document_id"].isna().tolist() == [False, True, False, True]


def test_evaluation_boundaries_and_field_separation(raw_dataset):
    records = prepare_records(raw_dataset)
    manifest = build_evaluation_manifest(records, build_sentence_corpus(records))
    for split, (inference, gold) in (
        ("dev", split_evaluation_records(manifest)),
        ("test", split_evaluation_records(manifest, split="test")),
    ):
        assert inference.columns.tolist() == ["record_id", "claim"]
        assert gold.columns.tolist() == ["record_id", "verdict", "source_document_id"]
        assert inference["record_id"].tolist() == gold["record_id"].tolist() == [
            f"{split}:0", f"{split}:1",
        ]
        assert inference["claim"].tolist() == raw_dataset[split]["claim"]
        assert gold["source_document_id"].isna().tolist() == [False, True]
        expected_verdicts = ["REFUTED", "NEI"] if split == "dev" else ["SUPPORTED", "REFUTED"]
        assert gold["verdict"].tolist() == expected_verdicts

    for invalid_split in ("train", "validation"):
        with pytest.raises(ValueError, match="Expected evaluation split"):
            split_evaluation_records(manifest, invalid_split)
