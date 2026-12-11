# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "datasets", "marimo", "matplotlib", "numpy", "pandas", "pydantic",
#   "python-dotenv", "rank-bm25", "scikit-learn",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import json
    import os
    import platform
    import re
    import shutil
    import subprocess
    import sys
    from datetime import datetime, timezone
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    import marimo as mo

    return (
        PackageNotFoundError, Path, datetime, json, mo, os, platform,
        re, shutil, subprocess, sys, timezone, version,
    )


@app.cell
def _(mo):
    mo.md("""
    # Phase 1.4B — Molab environment

    Run on a Python server (local or Molab), not a WebAssembly preview.
    This notebook checks imports and hardware only; it loads no data or models.
    A notebook import does **not** supply the repository source.

    Upload/extract a trusted repository snapshot separately, keeping
    `pyproject.toml` and `src/retrieval/environment_probe.py` under the same root.
    Enter that root below. The source test runs only when you click its button.
    `check_connection()` confirms a source import, not a network connection.
    No credentials or `.env` files are read by this notebook.
    """)



@app.cell
def _(Path, mo):
    _candidates = [Path.cwd(), Path.cwd().parent]
    _default = next(
        (str(p) for p in _candidates
         if (p / "src/retrieval/environment_probe.py").is_file()),
        "",
    )
    repository_root = mo.ui.text(value=_default, label="Repository root", full_width=True)
    manual_sha = mo.ui.text(label="Snapshot commit SHA (optional, full 40 hex characters)")
    run_source_test = mo.ui.run_button(label="Run Source Import Test")
    mo.vstack([repository_root, manual_sha, run_source_test])
    return manual_sha, repository_root, run_source_test


@app.cell
def _(Path, os, platform, shutil, subprocess):
    def ram_info():
        """Read physical RAM without adding a dependency; unknown is explicit."""
        try:
            if platform.system() == "Windows":
                import ctypes

                class MemoryStatus(ctypes.Structure):
                    _fields_ = [
                        ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("page_total", ctypes.c_ulonglong),
                        ("page_available", ctypes.c_ulonglong),
                        ("virtual_total", ctypes.c_ulonglong),
                        ("virtual_available", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong),
                    ]

                status = MemoryStatus()
                status.length = ctypes.sizeof(status)
                if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    raise OSError("RAM query failed")
                total = status.total
                method = "GlobalMemoryStatusEx"
            elif Path("/proc/meminfo").is_file():
                line = next(
                    line for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemTotal:")
                )
                total = int(line.split()[1]) * 1024
                method = "/proc/meminfo"
            else:
                total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
                method = "sysconf"
            return {"status": "ok", "total_bytes": total, "method": method,
                    "scope": "host-visible physical RAM; container limit may differ"}
        except (OSError, AttributeError, ValueError, StopIteration):
            return {"status": "unknown", "total_bytes": None}

    def gpu_info():
        executable = shutil.which("nvidia-smi")
        if not executable:
            return {"status": "nvidia-smi unavailable", "available": None}
        try:
            result = subprocess.run(
                [executable, "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"status": type(exc).__name__, "available": None}
        if result.returncode:
            return {"status": "query failed", "available": None,
                    "returncode": result.returncode}
        rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        return {"status": "ok", "available": bool(rows),
                "columns": ["name", "memory_total_MiB", "driver_version"], "gpus": rows}

    return gpu_info, ram_info


@app.cell
def _(PackageNotFoundError, subprocess, sys, version):
    def dependency_checks():
        dependencies = {
            "datasets": "datasets", "marimo": "marimo",
            "matplotlib": "matplotlib", "numpy": "numpy", "pandas": "pandas",
            "pydantic": "pydantic", "python-dotenv": "dotenv",
            "rank-bm25": "rank_bm25", "scikit-learn": "sklearn",
        }
        checks = []
        for distribution, module in dependencies.items():
            try:
                installed = version(distribution)
            except PackageNotFoundError:
                installed = "unknown"
            # Isolate imports; discard package output and exception messages.
            code = (
                "import importlib\n"
                "try:\n"
                f"    importlib.import_module({module!r})\n"
                "except Exception as exc:\n"
                "    print(type(exc).__name__)\n"
                "    raise SystemExit(1)\n"
            )
            try:
                result = subprocess.run(
                    [sys.executable, "-c", code], capture_output=True,
                    text=True, timeout=60, check=False,
                )
                status = "ok" if result.returncode == 0 else "import failed"
            except (OSError, subprocess.TimeoutExpired) as exc:
                status = type(exc).__name__
            checks.append({"distribution": distribution, "module": module,
                           "version": installed, "import_status": status})
        return checks

    return (dependency_checks,)


@app.cell
def _(Path, re, subprocess, sys):
    def source_revision(root, entered_sha):
        revision = {"sha": "unknown", "origin": "unknown", "dirty": "unknown"}
        # Never attribute a parent repository's SHA to an uploaded snapshot.
        if (root / ".git").exists():
            try:
                result = subprocess.run(
                    ["git", "-C", str(root), "rev-parse", "HEAD"],
                    capture_output=True, text=True, timeout=10, check=False,
                )
                if result.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40}", result.stdout.strip()):
                    revision = {"sha": result.stdout.strip(), "origin": "git",
                                "dirty": "unknown"}
                    status = subprocess.run(
                        ["git", "-C", str(root), "status", "--porcelain"],
                        capture_output=True, text=True, timeout=10, check=False,
                    )
                    if status.returncode == 0:
                        revision["dirty"] = bool(status.stdout.strip())
            except (OSError, subprocess.TimeoutExpired):
                pass
        if revision["origin"] == "unknown" and entered_sha.strip():
            if re.fullmatch(r"[0-9a-fA-F]{40}", entered_sha.strip()):
                revision.update(sha=entered_sha.strip(), origin="manual (unverified)")
            else:
                revision["note"] = "Invalid manual SHA; expected 40 hex characters"
        return revision

    def test_source(root):
        probe = root / "src/retrieval/environment_probe.py"
        if not (root / "pyproject.toml").is_file() or not probe.is_file():
            return {"status": "failed", "reason": "Repository root/source files missing"}
        # Fresh interpreter prevents stale modules from passing after a root change.
        code = (
            "import pathlib, sys\n"
            "sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / 'src'))\n"
            "from retrieval import environment_probe\n"
            "assert pathlib.Path(environment_probe.__file__).resolve() == "
            "pathlib.Path(sys.argv[2]).resolve()\n"
            "assert environment_probe.check_connection() == "
            "'Repository source import successful.'\n"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", code, str(root), str(probe)],
                cwd=root, capture_output=True, text=True, timeout=15, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"status": "failed", "reason": type(exc).__name__}
        return {"status": "ok" if result.returncode == 0 else "failed",
                "returncode": result.returncode,
                "message": "Repository source import successful."
                if result.returncode == 0 else "Import or probe assertion failed"}

    return source_revision, test_source


@app.cell
def _(datetime, dependency_checks, gpu_info, os, platform, ram_info, sys, timezone):
    environment = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {"version": platform.python_version(),
                   "required": ">=3.13,<3.14", "matches": sys.version_info[:2] == (3, 13)},
        "os": platform.system(), "os_release": platform.release(),
        "architecture": platform.machine(), "logical_cpu_count": os.cpu_count(),
        "ram": ram_info(), "gpu": gpu_info(), "dependencies": dependency_checks(),
    }
    return (environment,)


@app.cell
def _(
    Path, manual_sha, repository_root, run_source_test, source_revision, test_source,
):
    _root_text = repository_root.value.strip()
    _root = Path(_root_text).expanduser().resolve() if _root_text else None
    source = {
        "repository_root": str(_root) if _root else "unknown",
        "revision": source_revision(_root, manual_sha.value)
        if _root else {"sha": "unknown", "origin": "unknown", "dirty": "unknown"},
        "import_test": test_source(_root) if run_source_test.value and _root
        else {"status": "not_run", "reason": "Set repository root and click test button"},
    }
    return (source,)


@app.cell
def _(datetime, environment, json, mo, source, timezone):
    report = {
        "schema_version": 1,
        "report_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment, "source": source,
    }
    report_json = json.dumps(report, indent=2, ensure_ascii=False)
    mo.vstack([
        mo.md("Rerun the environment cell after installing packages or changing hardware. "
              "After changing the repository root, click the source test again. "
              "Review the report before downloading; a download does not imply all checks passed."),
        mo.ui.table(environment["dependencies"]),
        mo.md(f"```json\n{report_json}\n```"),
        mo.download(data=report_json.encode("utf-8"), filename="molab_environment_report.json",
                    mimetype="application/json", label="Download JSON environment report"),
    ])
    return report, report_json


if __name__ == "__main__":
    app.run()
