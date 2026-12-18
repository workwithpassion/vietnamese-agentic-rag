"""Read-only checks for the frozen matched dev pilot."""

import hashlib
import json
from pathlib import Path

from evaluation import dataset
from llm.gemini_client import GeminiClient, GeminiConfig
from llm.qwen_client import QwenClient, QwenConfig
from retrieval.bm25 import BM25Retriever
from scripts.check_reproducibility import fingerprint, loaded_cache_revision
from verification import direct_llm, naive_rag

PROTOCOL_PATH = Path("experiments/results/matched/matched_dev_pilot_v1/protocol.json")
PROTOCOL_SHA256 = "cd442021c37ee683506c608fad73561cb4ca2f1a31f86cfeccaf2c1a9aba6807"
PROTOCOL_SIZE = 2587
INPUT_COLUMNS = ("record_id", "claim")
GOLD_COLUMNS = ("record_id", "verdict", "source_document_id")
DOCUMENT_COLUMNS = ("document_id", "text")


def canonical_bytes(value) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def validate_protocol(protocol: dict) -> None:
    content = canonical_bytes(protocol)
    if len(content) != PROTOCOL_SIZE or sha256(content) != PROTOCOL_SHA256:
        raise ValueError("Protocol differs from the frozen matched pilot")
    for method, version, fingerprint_fn in (
        ("B1", direct_llm.B1_PROMPT_VERSION, direct_llm.prompt_fingerprint),
        ("B2", naive_rag.B2_PROMPT_VERSION, naive_rag.prompt_fingerprint),
    ):
        config = protocol["methods"][method]
        if (config["prompt_version"], config["prompt_sha256"]) != (version, fingerprint_fn()):
            raise ValueError(f"{method} prompt differs from the frozen protocol")
    if protocol["methods"]["B2"]["retrieval_top_k"] != naive_rag.B2_TOP_K:
        raise ValueError("B2 top_k differs from the frozen protocol")


def load_protocol(path: Path, expected_sha256: str = PROTOCOL_SHA256) -> dict:
    content = path.read_bytes()
    if expected_sha256 != PROTOCOL_SHA256 or sha256(content) != expected_sha256:
        raise ValueError("Frozen protocol SHA-256 mismatch")
    protocol = json.loads(content)
    validate_protocol(protocol)
    return protocol


def configured_client(protocol: dict, provider: str):
    settings = dict(protocol["backbones"][provider])
    settings.pop("provider")
    if provider == "Qwen":
        return QwenClient(QwenConfig(**settings))
    return GeminiClient(GeminiConfig(**settings))


def verify_dataset(protocol: dict, raw_dataset):
    if (
        protocol["dataset_id"] != dataset.DATASET_ID
        or protocol["dataset_revision"] != dataset.DATASET_REVISION
        or loaded_cache_revision(raw_dataset.cache_files) != dataset.DATASET_REVISION
    ):
        raise ValueError("Loaded dataset revision differs from the frozen protocol")
    records = dataset.prepare_records(raw_dataset)
    corpus = dataset.build_sentence_corpus(records)
    manifest = dataset.build_evaluation_manifest(records, corpus)
    inputs, gold = dataset.split_evaluation_records(manifest, split=protocol["split"])
    documents = dataset.build_retrieval_documents(corpus)
    frames = {
        "dev_inference_inputs": (inputs, INPUT_COLUMNS),
        "dev_gold_records": (gold, GOLD_COLUMNS),
        "retrieval_documents": (documents, DOCUMENT_COLUMNS),
        "test_manifest": (
            manifest.loc[manifest["split"].eq("test")],
            ("record_id", "split", "claim", "verdict", "source_document_id"),
        ),
    }
    for key, (frame, columns) in frames.items():
        if fingerprint(frame, columns) != protocol["dataset_fingerprints"][key]:
            raise ValueError(f"Dataset fingerprint mismatch for {key}")
    return inputs, gold, documents


def select_pilot(frame, protocol: dict):
    return frame.set_index("record_id", verify_integrity=True).loc[
        protocol["pilot_record_ids"]
    ].reset_index()


def verify_pilot(inputs, protocol: dict) -> None:
    if (
        tuple(inputs.columns) != INPUT_COLUMNS
        or inputs["record_id"].tolist() != protocol["pilot_record_ids"]
        or fingerprint(inputs, INPUT_COLUMNS) != protocol["pilot_fingerprint"]
    ):
        raise ValueError("Pilot inputs differ from the frozen protocol")


def build_verified_retriever(documents, protocol: dict) -> BM25Retriever:
    if fingerprint(documents, DOCUMENT_COLUMNS) != protocol["dataset_fingerprints"]["retrieval_documents"]:
        raise ValueError("BM25 corpus differs from the frozen protocol")
    retriever = BM25Retriever(documents)
    actual = {"corpus": "train_only", **retriever.configuration(naive_rag.B2_TOP_K)}
    if actual != protocol["retrieval_configuration"]:
        raise ValueError("BM25 configuration differs from the frozen protocol")
    return retriever


def execution_schedule(protocol: dict) -> list[dict]:
    order = protocol["execution_policy"]["execution_order"]
    tasks = []
    for provider in order["provider_order"]:
        for index, record_id in enumerate(protocol["pilot_record_ids"]):
            for method in order["odd_index" if index % 2 else "even_index"]:
                tasks.append({
                    "execution_index": len(tasks) + 1,
                    "attempt_index": 1,
                    "provider": provider,
                    "method": method,
                    "record_id": record_id,
                })
    return tasks
