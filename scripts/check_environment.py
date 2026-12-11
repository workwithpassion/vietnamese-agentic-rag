"""Verify the local research environment without reading credentials."""

import platform
import shutil
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

# Core research and Gemini SDK imports; optional GPU packages are not checked locally.
RESEARCH_DEPENDENCIES = {
    "datasets": "datasets",
    "google-genai": "google.genai",
    "marimo": "marimo",
    "matplotlib": "matplotlib",
    "numpy": "numpy",
    "pandas": "pandas",
    "pydantic": "pydantic",
    "python-dotenv": "dotenv",
    "rank-bm25": "rank_bm25",
    "scikit-learn": "sklearn",
}
DEV_TOOLS = ("pytest", "ruff")


def installed_version(distribution):
    """Read the installed version from local package metadata."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "version unavailable"


def main():
    """Report each check and return a nonzero status on failure."""
    print(f"Python: {platform.python_version()}")
    print(f"OS: {platform.system()} {platform.release()}")
    print(f"Architecture: {platform.machine()}")

    passed = sys.version_info[:2] == (3, 13)
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] Python 3.13")

    for distribution, module in RESEARCH_DEPENDENCIES.items():
        try:
            import_module(module)
        except Exception as exc:  # noqa: BLE001
            # Exception messages from imports may contain environment details.
            print(f"[FAIL] {distribution}: {module} import raised {type(exc).__name__}")
            passed = False
        else:
            print(f"[PASS] {distribution} {installed_version(distribution)}")

    for tool in DEV_TOOLS:
        if shutil.which(tool):
            print(f"[PASS] {tool} {installed_version(tool)} (CLI available)")
        else:
            print(f"[FAIL] {tool}: CLI not found on PATH")
            passed = False

    print(f"Environment check: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
