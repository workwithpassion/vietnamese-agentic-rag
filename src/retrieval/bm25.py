"""Deterministic lexical retrieval over ordered evidence documents."""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from numbers import Integral

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

TOKEN_PATTERN = r"[^\W_]+"
K1, B, EPSILON = 1.5, 0.75, 0.25


def tokenize(text: str) -> list[str]:
    """Keep Vietnamese accents, stopwords, and numbers."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    return re.findall(TOKEN_PATTERN, unicodedata.normalize("NFC", text).casefold())


class BM25Retriever:
    def __init__(self, documents: pd.DataFrame | Iterable[Mapping[str, str]]):
        rows = documents.to_dict("records") if isinstance(documents, pd.DataFrame) else list(documents)
        if not rows:
            raise ValueError("Corpus must contain at least one document")
        if any(not isinstance(row, Mapping) or set(row) != {"document_id", "text"} for row in rows):
            raise ValueError("Each document must contain only document_id and text")
        self._document_ids = tuple(row["document_id"] for row in rows)
        self._texts = tuple(row["text"] for row in rows)
        if any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in self._document_ids):
            raise ValueError("Document IDs must be nonempty strings")
        if len(set(self._document_ids)) != len(self._document_ids):
            raise ValueError("Document IDs must be unique")
        self._tokenized_corpus = tuple(tuple(tokenize(text)) for text in self._texts)
        if any(not tokens for tokens in self._tokenized_corpus):
            raise ValueError("Every document must contain at least one token")
        self._ids = np.asarray(self._document_ids, dtype=str)
        self._index = BM25Okapi(self._tokenized_corpus, k1=K1, b=B, epsilon=EPSILON)

    @property
    def document_ids(self) -> tuple[str, ...]:
        return self._document_ids

    @property
    def tokenized_corpus(self) -> tuple[tuple[str, ...], ...]:
        return self._tokenized_corpus

    def configuration(self, top_k: int) -> dict:
        return {
            "retriever": type(self._index).__name__,
            "k1": self._index.k1,
            "b": self._index.b,
            "epsilon": self._index.epsilon,
            "score_filter": "positive_only",
            "tie_breaking": "document_id_ascending",
            "token_pattern": TOKEN_PATTERN,
            "top_k": top_k,
        }

    def index_stats(self) -> dict:
        return {
            "documents": len(self.document_ids),
            "vocabulary_size": len(self._index.idf),
            "average_document_length": self._index.avgdl,
            "min_document_length": min(self._index.doc_len),
            "max_document_length": max(self._index.doc_len),
        }

    def inspect_token(self, token: str) -> dict:
        return {
            "token": token,
            "document_frequency": sum(token in counts for counts in self._index.doc_freqs),
            "idf": self._index.idf.get(token),
        }

    def retrieve(self, query: str, top_k: int) -> list[dict]:
        if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._index.get_scores(tokens)
        positive = np.flatnonzero(scores > 0)
        order = np.lexsort((self._ids[positive], -scores[positive]))
        return [
            {
                "document_id": self.document_ids[position],
                "text": self._texts[position],
                "score": float(scores[position]),
                "rank": rank,
            }
            for rank, position in enumerate(positive[order][:top_k], start=1)
        ]
