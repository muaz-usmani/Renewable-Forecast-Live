import os
from pathlib import Path

import pytest

# Set before any test module imports rfl: rfl.config reads the file once per process.
os.environ["RFL_CONFIG"] = str(Path(__file__).with_name("config.toml"))


@pytest.fixture(autouse=True)
def _no_project_data(tmp_path, monkeypatch):
    """Run every test in an empty folder: a test that reads data/ fails here as it would in CI."""
    monkeypatch.chdir(tmp_path)
