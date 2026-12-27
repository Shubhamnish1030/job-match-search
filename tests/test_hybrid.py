"""Hybrid search tests. Offline: the fake embedder stands in for the model."""
import numpy as np
import pytest

from jobmatch.data import job_text, load_jobs
from jobmatch.hybrid import HybridSearch, scale_to_unit
from jobmatch.index import JobIndex
from test_jobmatch import FakeEmbedder

DOCS = [
    {"id": "A", "title": "Python developer", "description": "Write backend services.", "skills": ["python"]},
    {"id": "B", "title": "Kubernetes engineer", "description": "Run clusters.", "skills": ["kubernetes"]},
    {"id": "C", "title": "Designer", "description": "Draw screens.", "skills": ["figma"]},
]


@pytest.fixture
def small_index():
    return JobIndex(DOCS, np.eye(3, dtype=np.float32))  # each job points its own way


def test_scale_to_unit():
    assert np.allclose(scale_to_unit([2.0, 4.0, 3.0]), [0.0, 1.0, 0.5])
    assert np.allclose(scale_to_unit([0.0, 0.0]), [0.0, 0.0])
    assert np.allclose(scale_to_unit([5.0, 5.0]), [0.0, 0.0])  # no job stands out
    assert scale_to_unit([]).size == 0


def test_share_of_one_is_pure_semantic_and_zero_is_pure_keyword(small_index):
    toward_c = np.array([0.0, 0.1, 1.0], dtype=np.float32)
    semantic_only = HybridSearch(small_index, semantic_share=1.0).search("kubernetes", toward_c, k=1)
    keyword_only = HybridSearch(small_index, semantic_share=0.0).search("kubernetes", toward_c, k=1)
    assert semantic_only[0][0]["id"] == "C"
    assert keyword_only[0][0]["id"] == "B"


def test_a_keyword_match_breaks_a_semantic_near_tie(small_index):
    near_tie = np.array([0.50, 0.49, 0.0], dtype=np.float32)  # A barely ahead of B on meaning
    results = HybridSearch(small_index).search("kubernetes", near_tie, k=3)
    assert [job["id"] for job, _ in results] == ["B", "A", "C"]


def test_query_with_no_known_words_falls_back_to_the_semantic_order(small_index):
    vector = np.array([0.2, 0.9, 0.5], dtype=np.float32)
    results = HybridSearch(small_index).search("zzz qqq", vector, k=3)
    assert [job["id"] for job, _ in results] == ["B", "C", "A"]


def test_scores_stay_between_zero_and_one_and_come_out_sorted():
    jobs = load_jobs()
    embedder = FakeEmbedder([job_text(j) for j in jobs])
    hybrid = HybridSearch(JobIndex.build(jobs, embedder))
    results = hybrid.search("python sql", embedder.embed_query("python sql"), k=len(jobs))
    scores = [score for _, score in results]
    assert len(results) == len(jobs)
    assert scores == sorted(scores, reverse=True)
    assert scores[0] <= 1.0 + 1e-6 and scores[-1] >= 0.0


def test_search_respects_allowed_ids_and_k(small_index):
    vector = np.array([0.9, 0.5, 0.1], dtype=np.float32)
    results = HybridSearch(small_index).search("python", vector, k=1, allowed={"B", "C"})
    assert [job["id"] for job, _ in results] == ["B"]
