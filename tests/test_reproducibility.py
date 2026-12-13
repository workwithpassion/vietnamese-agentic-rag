"""Offline tests for the canonical text-table fingerprints."""

import hashlib

import pandas as pd
import pytest

from scripts.check_reproducibility import fingerprint, loaded_cache_revision

COLUMNS = ("record_id", "claim")


def test_fingerprint_matches_canonical_utf8_and_ignores_index():
    frame = pd.DataFrame({"claim": [" bằng chứng\r\n"], "record_id": ["dev:0"]}, index=[7])
    canonical = '{"columns":["record_id","claim"],"rows":[["dev:0"," bằng chứng\\r\\n"]]}'
    expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    assert fingerprint(frame, COLUMNS) == expected
    assert fingerprint(frame.reset_index(drop=True), COLUMNS) == expected


def test_fingerprint_changes_when_rows_are_reordered():
    frame = pd.DataFrame([("dev:0", "Một"), ("dev:1", "Hai")], columns=COLUMNS)
    assert fingerprint(frame, COLUMNS) != fingerprint(frame.iloc[::-1], COLUMNS)


@pytest.mark.parametrize("changed", ["nội dung ", "nội dung\n", "nội dung\r\n", "Nội dung"])
def test_fingerprint_preserves_exact_text(changed):
    original = pd.DataFrame([("dev:0", "nội dung")], columns=COLUMNS)
    edited = pd.DataFrame([("dev:0", changed)], columns=COLUMNS)
    assert fingerprint(original, COLUMNS) != fingerprint(edited, COLUMNS)


@pytest.mark.parametrize("missing", [None, pd.NA, float("nan"), pd.NaT])
def test_fingerprint_serializes_missing_as_null(missing):
    frame = pd.DataFrame([("dev:0", missing)], columns=COLUMNS, dtype=object)
    canonical = b'{"columns":["record_id","claim"],"rows":[["dev:0",null]]}'
    expected = hashlib.sha256(canonical).hexdigest()

    assert fingerprint(frame, COLUMNS) == expected
    for literal in ("", "null"):
        frame.loc[0, "claim"] = literal
        assert fingerprint(frame, COLUMNS) != expected


def test_cache_revision_requires_consistent_paths_for_all_splits():
    revision = "a" * 40
    files = {
        split: [{"filename": f"cache/{revision}/{split}.arrow"}]
        for split in ("train", "dev", "test")
    }
    assert loaded_cache_revision(files) == revision
    files["test"] = [{"filename": f"cache/{'b' * 40}/test.arrow"}]
    assert loaded_cache_revision(files) is None
    del files["test"]
    assert loaded_cache_revision(files) is None
