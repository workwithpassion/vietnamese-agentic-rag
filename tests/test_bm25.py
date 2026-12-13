"""Offline tests for the validated BM25 retrieval policy."""

import unicodedata

import pandas as pd
import pytest

from retrieval.bm25 import BM25Retriever, tokenize


@pytest.fixture
def documents():
    return [
        {"document_id": "D02", "text": "Truyện Kiều"},
        {"document_id": "D01", "text": "truyện kiều"},
        {"document_id": "D03", "text": "Bóng đá"},
        {"document_id": "D04", "text": "Máy tính"},
        {"document_id": "D05", "text": "Đại dương"},
    ]


def test_tokenizer_keeps_accents_numbers_negation_and_stopwords():
    text = "NGUYỄN_DU không sinh năm 1766 và 1767."
    expected = ["nguyễn", "du", "không", "sinh", "năm", "1766", "và", "1767"]
    assert tokenize(text) == tokenize(unicodedata.normalize("NFD", text)) == expected
    assert tokenize("Việt Viet") == ["việt", "viet"]
    assert tokenize("Straße") == ["strasse"]
    with pytest.raises(TypeError, match="string"):
        tokenize(None)


@pytest.mark.parametrize("query", ["", "  ", "?!__", "unseenqwerty"])
def test_empty_and_unknown_queries(documents, query):
    assert BM25Retriever(documents).retrieve(query, 10) == []


@pytest.mark.parametrize("top_k", [0, -1, 1.0, "2", False, True, None])
def test_invalid_top_k(documents, top_k):
    with pytest.raises(ValueError, match="positive integer"):
        BM25Retriever(documents).retrieve("Kiều", top_k)


def test_rejects_invalid_and_duplicate_corpus_rows(documents):
    with pytest.raises(ValueError, match="at least one"):
        BM25Retriever([])
    with pytest.raises(ValueError, match="unique"):
        BM25Retriever([documents[0], documents[0]])
    with pytest.raises(ValueError, match="only"):
        BM25Retriever([{**documents[0], "verdict": "SUPPORTED"}])
    with pytest.raises(ValueError, match="nonempty"):
        BM25Retriever([{**documents[0], "document_id": " "}])
    with pytest.raises(TypeError, match="string"):
        BM25Retriever([{**documents[0], "text": None}])
    with pytest.raises(ValueError, match="token"):
        BM25Retriever([*documents, {"document_id": "D06", "text": "___ ?!"}])


def test_ties_prefix_and_corpus_alignment(documents):
    frame = pd.DataFrame(documents)
    retriever = BM25Retriever(frame)
    frame.loc[0, "text"] = "changed after indexing"
    ranked = retriever.retrieve("Truyện Kiều", 10)
    assert [row["document_id"] for row in ranked] == ["D01", "D02"]
    assert [row["text"] for row in ranked] == ["truyện kiều", "Truyện Kiều"]
    assert [row["rank"] for row in ranked] == [1, 2]
    assert ranked[0]["score"] == ranked[1]["score"] > 0
    assert retriever.retrieve("Truyện Kiều", 1) == ranked[:1]
    assert BM25Retriever(reversed(documents)).retrieve("Truyện Kiều", 10) == ranked


def test_scores_sort_descending_and_exclude_nonpositive(documents):
    documents[0]["text"] = "Kiều Kiều Kiều"
    ranked = BM25Retriever(documents).retrieve("Kiều", 10)
    assert [row["document_id"] for row in ranked] == ["D02", "D01"]
    assert ranked[0]["score"] > ranked[1]["score"] > 0
    assert BM25Retriever(documents[:2]).retrieve("Kiều", 10) == []
    assert BM25Retriever(documents[1:3]).retrieve("Kiều", 10) == []
