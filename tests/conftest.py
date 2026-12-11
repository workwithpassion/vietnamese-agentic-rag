"""Fixtures shared by the local offline tests."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def workspace_tmp_path():
    # Use the checkout's permissions instead of the Windows profile's pytest temp root.
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(dir=root, prefix=".pytest-workspace-") as directory:
        yield Path(directory)
