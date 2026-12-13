"""Check ViWikiFC experiment inputs and record the active runtime."""

import argparse
import hashlib
import io
import json
import platform
import re
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evaluation import dataset as viwikifc

GIT_SHA = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
SHA256 = re.compile(r"[0-9a-f]{64}")
SOURCE_MANIFEST = "source_manifest.json"
SOURCE_DIRS = ("src", "scripts", "notebooks")
SOURCE_CONFIG = (".python-version", "pyproject.toml", "uv.lock")
PACKAGES = (
    "datasets", "pandas", "numpy", "rank-bm25", "scikit-learn", "pydantic",
    "marimo", "huggingface-hub", "google-genai", "torch", "transformers",
    "accelerate", "safetensors",
)
EXPECTED = {
    "total_records": 20919,
    "corpus_documents": 3812,
    "dev_records": 2090,
    "test_records": 2091,
    "dev_sources_available": 2088,
    "test_sources_available": 2091,
}


def fingerprint(frame: pd.DataFrame, columns: tuple[str, ...]) -> str:
    """Hash ordered cells from text columns with no index or dtype metadata."""
    rows = [
        [None if pd.isna(value) else value for value in row]
        for row in frame[list(columns)].itertuples(index=False, name=None)
    ]
    canonical = json.dumps(
        {"columns": columns, "rows": rows},
        ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def loaded_cache_revision(cache_files: dict[str, list[dict[str, str]]]) -> str | None:
    """Identify a common Hub revision from the Arrow cache paths for all splits."""
    revisions = set()
    for split in ("train", "dev", "test"):
        files = cache_files.get(split, [])
        if not files:
            return None
        for file in files:
            revision = Path(file["filename"]).parent.name
            if not GIT_SHA.fullmatch(revision):
                return None
            revisions.add(revision.lower())
    return next(iter(revisions)) if len(revisions) == 1 else None


def git_output(root: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *arguments],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _git_source(root: Path) -> dict | None:
    # A snapshot nested in another checkout must not inherit that checkout's SHA.
    if (root / ".git").exists():
        head = git_output(root, "rev-parse", "HEAD")
        if head and GIT_SHA.fullmatch(head):
            status = git_output(root, "status", "--porcelain", "--untracked-files=normal")
            return {"sha": head, "origin": "git", "dirty": None if status is None else bool(status)}
    return None


def export_source_snapshot(root: Path, output: Path) -> Path:
    """Archive an observed clean HEAD and write its source hashes alongside it."""
    source = _git_source(root)
    if source is None or source["dirty"] is not False:
        raise ValueError("Snapshot export requires a Git checkout with a confirmed clean working tree.")
    if output.suffix != ".zip":
        raise ValueError("Snapshot output must end in .zip.")
    sidecar = output.with_suffix(".manifest.json")
    for path in (output, sidecar):
        if path.exists():
            raise FileExistsError(f"Snapshot output already exists: {path}")

    result = subprocess.run(
        ["git", "-C", str(root), "archive", "--format=zip", source["sha"]],
        capture_output=True, timeout=30, check=True,
    )
    archive_bytes = result.stdout
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        files = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
            if name in SOURCE_CONFIG or (
                name.partition("/")[0] in SOURCE_DIRS and name.endswith(".py")
            )
        }
    manifest = {
        "schema_version": 1,
        "git_sha": source["sha"],
        "git_dirty_at_export": source["dirty"],
        "archive_name": output.name,
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "files": files,
    }
    with output.open("xb") as file:
        file.write(archive_bytes)
    try:
        with sidecar.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(manifest, file, indent=2, sort_keys=True)
            file.write("\n")
    except OSError:
        output.unlink()
        raise
    return sidecar


def _snapshot_source(root: Path, manifest_path: Path) -> dict:
    root = root.resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported source snapshot manifest.")
    sha = manifest.get("git_sha")
    archive_name = manifest.get("archive_name")
    archive_sha = manifest.get("archive_sha256")
    files = manifest.get("files")
    if (
        not isinstance(sha, str) or not GIT_SHA.fullmatch(sha)
        or manifest.get("git_dirty_at_export") is not False
        or not isinstance(archive_name, str) or not archive_name.endswith(".zip")
        or any(char in archive_name for char in ("/", "\\", ":"))
        or not isinstance(archive_sha, str) or not SHA256.fullmatch(archive_sha)
        or not isinstance(files, dict) or not files
    ):
        raise ValueError("Invalid source snapshot identity.")

    actual_paths = {
        path.relative_to(root).as_posix()
        for folder in SOURCE_DIRS
        for path in (root / folder).rglob("*.py")
    }
    actual_paths.update(name for name in SOURCE_CONFIG if (root / name).exists())
    if files.keys() != actual_paths:
        missing = sorted(files.keys() - actual_paths)
        added = sorted(actual_paths - files.keys())
        raise ValueError(f"Snapshot file list mismatch (missing: {missing}, added: {added}).")
    for name, expected in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Snapshot source file is outside the root or missing: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Snapshot file SHA256 mismatch: {name}")

    archive = root / archive_name
    archive_present = archive.exists()
    if archive_present and hashlib.sha256(archive.read_bytes()).hexdigest() != archive_sha:
        raise ValueError("Snapshot archive SHA256 mismatch.")
    return {
        "sha": sha.lower(),
        "origin": "snapshot (manifest verified)",
        "dirty": None,
        "git_dirty_at_export": False,
        "archive_name": archive_name,
        "archive_sha256": archive_sha,
        "archive_verified": archive_present,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_files_verified": len(files),
    }


def source_info(root: Path, manual_sha: str | None) -> dict:
    observed = _git_source(root)
    if observed is not None:
        return observed
    manifest = root / SOURCE_MANIFEST
    if manifest.exists():
        source = _snapshot_source(root, manifest)
        if manual_sha is not None and manual_sha.lower() != source["sha"]:
            raise ValueError("Manual source SHA disagrees with the snapshot manifest.")
        return source
    if manual_sha is not None:
        if not GIT_SHA.fullmatch(manual_sha):
            raise ValueError("Manual source SHA must be a full 40- or 64-character Git SHA.")
        return {"sha": manual_sha.lower(), "origin": "manual (unverified)", "dirty": None}
    return {"sha": None, "origin": "unknown", "dirty": None}


def installed_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def gpu_info(torch_version: str | None) -> dict:
    info = {
        "probe_status": "torch_not_installed",
        "torch_runtime_version": None,
        "cuda_build_version": None,
        "cuda_available": None,
        "cuda_device_count": None,
        "default_device": None,
        "default_device_bf16_supported": None,
    }
    if torch_version is None:
        return info
    try:
        import torch

        info["torch_runtime_version"] = str(torch.__version__)
        info["cuda_build_version"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_device_count"] = torch.cuda.device_count()
        if info["cuda_available"]:
            info["default_device"] = torch.cuda.get_device_name()
            info["default_device_bf16_supported"] = torch.cuda.is_bf16_supported()
        info["probe_status"] = "ok"
    except Exception as exc:  # noqa: BLE001 -- optional GPU diagnostics must not stop the check
        info["probe_status"] = "probe_error"
        info["error_type"] = type(exc).__name__
    return info


def build_report(source: dict, run_at: datetime) -> dict:
    packages = {name: installed_version(name) for name in PACKAGES}
    raw_dataset = viwikifc.load_viwikifc()
    # Datasets can fall back to a different cached revision when the Hub is unreachable.
    cache_revision = loaded_cache_revision(raw_dataset.cache_files)
    records = viwikifc.prepare_records(raw_dataset)
    corpus = viwikifc.build_sentence_corpus(records)
    documents = viwikifc.build_retrieval_documents(corpus)
    manifest = viwikifc.build_evaluation_manifest(records, corpus)
    dev_inputs, dev_gold = viwikifc.split_evaluation_records(manifest)
    test_manifest = manifest.loc[manifest["split"].eq("test")]

    actual = {
        "total_records": len(records),
        "corpus_documents": len(documents),
        "dev_records": len(dev_inputs),
        "test_records": len(test_manifest),
        "dev_sources_available": int(dev_gold["source_document_id"].notna().sum()),
        "test_sources_available": int(test_manifest["source_document_id"].notna().sum()),
    }
    checks = {
        key: {"expected": expected, "actual": actual[key], "passed": actual[key] == expected}
        for key, expected in EXPECTED.items()
    }
    checks["loaded_dataset_revision"] = {
        "expected": viwikifc.DATASET_REVISION,
        "actual": cache_revision,
        "passed": cache_revision == viwikifc.DATASET_REVISION,
    }
    return {
        "report_kind": "reproducibility_preflight",
        "schema_version": 1,
        "fingerprint_format": "ordered-json-columns-rows-v1",
        "generated_at_utc": run_at.isoformat(),
        "environment": {
            "python": platform.python_version(),
            "os": platform.system(),
            "architecture": platform.machine(),
            "packages": packages,
            "gpu": gpu_info(packages["torch"]),
        },
        "dataset": {"id": viwikifc.DATASET_ID, "revision": viwikifc.DATASET_REVISION},
        "source": source,
        "validation": {"passed": all(check["passed"] for check in checks.values()), "checks": checks},
        "fingerprints": {
            "retrieval_documents": fingerprint(documents, ("document_id", "text")),
            "dev_inference_inputs": fingerprint(dev_inputs, ("record_id", "claim")),
            "dev_gold_records": fingerprint(dev_gold, ("record_id", "verdict", "source_document_id")),
            "test_manifest": fingerprint(
                test_manifest, ("record_id", "split", "claim", "verdict", "source_document_id")
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-source", type=Path, metavar="ZIP", help="Export clean HEAD and a source manifest.")
    mode.add_argument("--source-only", action="store_true", help="Check source identity without loading the dataset.")
    parser.add_argument("--output", type=Path, help="New report path. Defaults to a dated file in setup.")
    parser.add_argument("--source-sha", help="Full Git SHA for an uploaded snapshot without Git metadata")
    args = parser.parse_args()
    if args.source_sha is not None and not GIT_SHA.fullmatch(args.source_sha):
        parser.error("--source-sha must be a full 40- or 64-character Git SHA")
    if args.export_source is not None and args.source_sha is not None:
        parser.error("--export-source observes Git HEAD directly.")
    try:
        if args.export_source is not None:
            manifest = export_source_snapshot(ROOT, args.export_source)
            print(f"Archive: {args.export_source}\nManifest: {manifest}")
            return 0
        source = source_info(ROOT, args.source_sha)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    if args.source_only:
        print(json.dumps(source, indent=2))
        return 0

    run_at = datetime.now(UTC)
    stamp = run_at.strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "experiments/results/setup" / f"reproducibility_preflight_{stamp}.json"
    if output.exists():
        parser.error(f"Report already exists: {output}")
    report = build_report(source, run_at)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")

    for key, check in report["validation"]["checks"].items():
        status = "PASS" if check["passed"] else "FAIL"
        print(f"{status} {key}: {check['actual']} (expected {check['expected']})")
    for name, sha in report["fingerprints"].items():
        print(f"SHA256 {name}: {sha}")
    print(f"Report: {output}")
    return 0 if report["validation"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
