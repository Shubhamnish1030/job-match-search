"""Fixtures shared by the test files. pytest loads this file by itself."""
import pytest

import jobmatch.__main__ as cli
from fakes import FakeEmbedder
from jobmatch.data import job_text, load_jobs


@pytest.fixture
def offline_cli(monkeypatch, tmp_path):
    """Make the command line use the fake embedder and keep its index in a temporary folder."""
    jobs = load_jobs()
    monkeypatch.setattr(cli, "Embedder", lambda: FakeEmbedder([job_text(j) for j in jobs]))
    monkeypatch.setattr(cli, "INDEX_PATH", tmp_path / "jobs_index.npz")
