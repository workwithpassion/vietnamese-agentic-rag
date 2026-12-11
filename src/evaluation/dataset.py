"""Prepare ViWikiFC records and keep inference inputs separate from gold data."""

import pandas as pd
from datasets import DatasetDict, load_dataset

DATASET_ID = "High-Will/ViWikiFC"
DATASET_REVISION = "0089cbaac1a58458893b11c5cc067c4a37843f8c"
SEED = 42
LABEL_MAPPING = {
    "Supports": "SUPPORTED",
    "Refutes": "REFUTED",
    "Not_Enough_Information": "NEI",
}


def load_viwikifc() -> DatasetDict:
    """Load all official splits from the exact research revision."""
    return load_dataset(DATASET_ID, revision=DATASET_REVISION)


def prepare_records(raw_dataset: DatasetDict) -> pd.DataFrame:
    """Keep every original row and add its split, stable ID, and normalized verdict."""
    frames = []
    for split in ("train", "dev", "test"):
        frame = raw_dataset[split].to_pandas()
        verdicts = frame["gold_label"].map(LABEL_MAPPING)
        unknown = frame.loc[verdicts.isna(), "gold_label"]
        if not unknown.empty:
            raise ValueError(f"Unknown gold label in {split}: {unknown.iloc[0]!r}")
        frames.append(
            frame.assign(
                split=split,
                record_id=[f"{split}:{position}" for position in range(len(frame))],
                verdict=verdicts,
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_sentence_corpus(records: pd.DataFrame) -> pd.DataFrame:
    """Group exact train evidence text and retain its source sentence IDs."""
    train = records.loc[records["split"].eq("train")]
    corpus = (
        train.groupby("evidence", sort=True)
        .agg(source_sentence_ids=("sentenceID", lambda ids: sorted(set(ids.dropna()))))
        .reset_index()
        .rename(columns={"evidence": "text"})
    )
    corpus["document_id"] = [f"S{position:04d}" for position in range(1, len(corpus) + 1)]
    return corpus[["document_id", "text", "source_sentence_ids"]]


def build_retrieval_documents(corpus: pd.DataFrame) -> pd.DataFrame:
    """Expose only the document ID and text to retrieval."""
    return corpus[["document_id", "text"]].copy()


def build_evaluation_manifest(
    records: pd.DataFrame, corpus: pd.DataFrame
) -> pd.DataFrame:
    """Map dev and test evidence to train documents without dropping unmatched rows."""
    document_for_text = dict(zip(corpus["text"], corpus["document_id"], strict=True))
    manifest = records.loc[records["split"].isin(("dev", "test"))].assign(
        source_document_id=lambda frame: frame["evidence"].map(document_for_text)
    )
    return manifest[
        ["record_id", "split", "claim", "verdict", "source_document_id"]
    ].reset_index(drop=True)


def split_evaluation_records(
    manifest: pd.DataFrame, split: str = "dev"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return aligned inference inputs and gold rows for one official evaluation split."""
    if split not in ("dev", "test"):
        raise ValueError(f"Expected evaluation split 'dev' or 'test', got {split!r}")
    active = manifest.loc[manifest["split"].eq(split)]
    inference = active[["record_id", "claim"]].reset_index(drop=True)
    gold = active[["record_id", "verdict", "source_document_id"]].reset_index(drop=True)
    return inference, gold
