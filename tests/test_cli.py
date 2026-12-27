"""Command-line tests. The real model is swapped for the fake embedder, so they run offline."""
import pytest

import jobmatch.__main__ as cli
from jobmatch.data import job_text, load_jobs
from test_jobmatch import FakeEmbedder


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    """Call main() with the given arguments and return what it printed."""
    jobs = load_jobs()
    monkeypatch.setattr(cli, "Embedder", lambda: FakeEmbedder([job_text(j) for j in jobs]))
    monkeypatch.setattr(cli, "INDEX_PATH", tmp_path / "jobs_index.npz")

    def call(*argv):
        cli.main(list(argv))
        return capsys.readouterr().out

    return call


def test_search_prints_k_scored_jobs_best_first(run):
    lines = run("search", "kubernetes go controllers", "-k", "3").splitlines()
    assert len(lines) == 3
    scores = [float(line.split()[0]) for line in lines]
    assert scores == sorted(scores, reverse=True)
    assert lines[0].split()[1] == "J24"
    assert "Kubernetes" in lines[0] and "INR " in lines[0]


def test_search_defaults_to_five_results(run):
    assert len(run("search", "python").splitlines()) == 5


def test_search_builds_the_index_once_and_reuses_it(run, monkeypatch):
    first = run("search", "python")
    assert cli.INDEX_PATH.exists()
    monkeypatch.setattr(cli.JobIndex, "build", lambda *a: pytest.fail("index was rebuilt"))
    assert run("search", "python") == first


def test_index_command_reports_how_many_jobs_it_saved(run):
    out = run("index")
    assert out.startswith(f"Indexed {len(load_jobs())} jobs")
    assert cli.INDEX_PATH.exists()


def test_a_command_is_required(run):
    with pytest.raises(SystemExit):
        run()
