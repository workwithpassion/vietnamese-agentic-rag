"""Offline tests for the canonical text-table fingerprints."""

import hashlib
import json
import shutil
import subprocess
from zipfile import ZipFile

import pandas as pd
import pytest

from scripts.check_reproducibility import (
    SOURCE_MANIFEST,
    export_source_snapshot,
    fingerprint,
    loaded_cache_revision,
    source_info,
)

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


@pytest.fixture
def source_snapshot(workspace_tmp_path):
    if shutil.which("git") is None:
        pytest.skip("Git is needed to test the snapshot exporter")
    checkout = workspace_tmp_path / "checkout"
    checkout.mkdir()
    for name in ("src/demo.py", "notebooks/demo.py", "pyproject.toml"):
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# source fixture\n", encoding="utf-8")

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(checkout), *args], capture_output=True, check=True, text=True,
        ).stdout.strip()

    git("init", "--quiet", "--template=")
    git("add", ".")
    # Create an isolated fixture commit without invoking repository hooks.
    sha = git(
        "-c", "user.name=Snapshot test", "-c", "user.email=snapshot@example.invalid",
        "commit-tree", git("write-tree"), "-m", "Snapshot fixture",
    )
    git("update-ref", "HEAD", sha)
    archive_path = workspace_tmp_path / "snapshot.zip"
    manifest_path = export_source_snapshot(checkout, archive_path)
    extracted = workspace_tmp_path / "extracted"
    with ZipFile(archive_path) as archive:
        archive.extractall(extracted)
    shutil.copyfile(manifest_path, extracted / SOURCE_MANIFEST)
    return checkout, extracted, archive_path, sha


def test_snapshot_export_and_provenance(source_snapshot):
    checkout, extracted, archive, sha = source_snapshot
    assert source_info(checkout, None) == {"sha": sha, "origin": "git", "dirty": False}
    observed = source_info(extracted, None)
    assert observed["origin"] == "snapshot (manifest verified)"
    assert observed["sha"] == sha and observed["dirty"] is None
    assert observed["git_dirty_at_export"] is False
    assert observed["source_files_verified"] == 3
    assert observed["archive_verified"] is False
    assert observed["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert observed["manifest_sha256"] == hashlib.sha256((extracted / SOURCE_MANIFEST).read_bytes()).hexdigest()
    shutil.copyfile(archive, extracted / archive.name)
    assert source_info(extracted, sha)["archive_verified"] is True
    with pytest.raises(ValueError, match="disagrees"):
        source_info(extracted, "b" * 40)


def test_dirty_git_checkout_rejects_export(source_snapshot):
    checkout, _, archive, sha = source_snapshot
    (checkout / "src/demo.py").write_text("# changed\n", encoding="utf-8")
    assert source_info(checkout, None) == {"sha": sha, "origin": "git", "dirty": True}
    with pytest.raises(ValueError, match="clean working tree"):
        export_source_snapshot(checkout, archive.with_name("dirty.zip"))


@pytest.mark.parametrize("change", ["modified", "missing", "added"])
def test_snapshot_detects_source_drift(source_snapshot, change):
    _, extracted, _, sha = source_snapshot
    path = extracted / "src/demo.py"
    if change == "modified":
        path.write_text("# changed\n", encoding="utf-8")
    elif change == "missing":
        path.unlink()
    else:
        path.with_name("extra.py").write_text("# extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch" if change == "modified" else "file list mismatch"):
        source_info(extracted, sha)


def test_snapshot_rejects_wrong_archive_and_invalid_manifest(source_snapshot):
    _, extracted, archive, sha = source_snapshot
    (extracted / archive.name).write_bytes(b"not the archive")
    with pytest.raises(ValueError, match="archive SHA256 mismatch"):
        source_info(extracted, sha)
    manifest_path = extracted / SOURCE_MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    manifest["archive_name"] = "../snapshot.zip"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid source snapshot identity"):
        source_info(extracted, sha)


def test_source_info_manual_and_unknown_are_distinct(workspace_tmp_path):
    assert source_info(workspace_tmp_path, None) == {"sha": None, "origin": "unknown", "dirty": None}
    assert source_info(workspace_tmp_path, "A" * 40) == {
        "sha": "a" * 40, "origin": "manual (unverified)", "dirty": None,
    }
    with pytest.raises(ValueError, match="full 40- or 64-character"):
        source_info(workspace_tmp_path, "short")
