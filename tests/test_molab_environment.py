"""Local runtime and uploaded-snapshot checks; these do not execute on Molab."""

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def notebook_app():
    spec = importlib.util.spec_from_file_location(
        "molab_environment", ROOT / "notebooks/00_molab_environment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


@pytest.fixture(scope="module")
def notebook(notebook_app):
    _, definitions = notebook_app.run()
    return definitions


def test_notebook_report_without_click(notebook):
    report = json.loads(notebook["report_json"])
    assert report["source"]["import_test"]["status"] == "not_run"
    dependencies = report["environment"]["dependencies"]
    assert len(dependencies) == 9
    assert {row["distribution"] for row in dependencies} == {
        "datasets", "marimo", "matplotlib", "numpy", "pandas", "pydantic",
        "python-dotenv", "rank-bm25", "scikit-learn",
    }
    assert all(row["import_status"] == "ok" for row in dependencies)
    assert report["environment"]["python"]["matches"] is True
    assert report["environment"]["python"]["required"] == ">=3.13,<3.14"


def test_repository_source(notebook):
    assert notebook["test_source"](ROOT)["status"] == "ok"
    revision = notebook["source_revision"](ROOT, "")
    assert revision["origin"] == "git"
    assert len(revision["sha"]) == 40


def test_uploaded_snapshot_without_git(notebook, workspace_tmp_path):
    # Uploaded source works without package installation or Git metadata.
    snapshot = workspace_tmp_path / "uploaded snapshot"
    probe = snapshot / "src/retrieval/environment_probe.py"
    probe.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "src/retrieval/environment_probe.py", probe)
    shutil.copyfile(ROOT / "pyproject.toml", snapshot / "pyproject.toml")
    assert notebook["test_source"](snapshot)["status"] == "ok"
    revision = notebook["source_revision"](snapshot, "")
    assert revision["sha"] == "unknown"
    assert revision["origin"] == "unknown"
    revision = notebook["source_revision"](snapshot, "a" * 40)
    assert revision["sha"] == "a" * 40
    assert revision["origin"] == "manual (unverified)"
    assert notebook["source_revision"](snapshot, "invalid")["sha"] == "unknown"
    # A previously imported valid probe must not hide changed snapshot source.
    probe.write_text("def check_connection():\n    return 'wrong result'\n")
    assert notebook["test_source"](snapshot)["status"] == "failed"


def test_missing_source(notebook, workspace_tmp_path):
    assert notebook["test_source"](workspace_tmp_path)["status"] == "failed"


@pytest.mark.parametrize("root, expected", [(str(ROOT), "ok"), ("", "not_run")])
def test_report_after_source_button(notebook_app, notebook, root, expected):
    _, definitions = notebook_app.run(defs={
        "environment": notebook["environment"],
        "repository_root": SimpleNamespace(value=root),
        "manual_sha": SimpleNamespace(value=""),
        "run_source_test": SimpleNamespace(value=True),
    })
    report = json.loads(definitions["report_json"])
    assert report["source"]["import_test"]["status"] == expected
    if not root:
        assert report["source"]["revision"]["sha"] == "unknown"
