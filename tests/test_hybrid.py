"""Hybrid search tests. Offline: the fake embedder stands in for the model."""
import numpy as np
import pytest

from fakes import FakeEmbedder
from jobmatch.data import job_text, load_jobs
from jobmatch.hybrid import expand_aliases, RRF_K, ranks_from_scores, reciprocal_rank_fusion, HybridSearch, scale_to_unit
from jobmatch.index import JobIndex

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


def test_ranks_from_scores_gives_one_to_the_best_and_keeps_ties_in_order():
    assert ranks_from_scores([0.2, 0.9, 0.5]) == [3, 1, 2]
    assert ranks_from_scores([0.5, 0.5, 0.9]) == [2, 3, 1]
    assert ranks_from_scores([]) == []


def test_ranks_from_scores_can_leave_zero_scores_unranked():
    assert ranks_from_scores([0.0, 2.0, 0.0, 1.0], positive_only=True) == [None, 1, None, 2]
    assert ranks_from_scores([0.0, 2.0, 0.0, 1.0]) == [3, 1, 4, 2]


def test_rrf_adds_one_over_k_plus_rank_and_scales_first_everywhere_to_one():
    fused = reciprocal_rank_fusion([[1, 2, 3], [1, 3, 2]])
    assert fused[0] == pytest.approx(1.0)  # first in both rankings
    expected = (1 / (RRF_K + 2) + 1 / (RRF_K + 3)) * (RRF_K + 1) / 2
    assert fused[1] == pytest.approx(expected) and fused[2] == pytest.approx(expected)


def test_rrf_with_the_usual_k_rewards_agreement_over_one_first_place():
    # item 0: first and fourth; item 1: second in both
    rankings = [[1, 2, 3, 4], [4, 2, 3, 1]]
    fused = reciprocal_rank_fusion(rankings)
    assert fused[1] > fused[0]
    sharp = reciprocal_rank_fusion(rankings, k=1)  # a small k makes a first place count for much more
    assert sharp[0] > sharp[1]


def test_rrf_gives_nothing_for_a_ranking_the_item_is_not_in():
    fused = reciprocal_rank_fusion([[1, 2], [None, 1]])
    assert fused[0] == pytest.approx(0.5)  # first in one ranking, absent from the other
    assert fused[1] > fused[0]
    assert reciprocal_rank_fusion([]).size == 0


def test_rrf_fusion_puts_a_job_both_rankings_agree_on_first(small_index):
    toward_b = np.array([0.0, 1.0, 0.2], dtype=np.float32)
    hybrid = HybridSearch(small_index, fusion="rrf")
    results = hybrid.search("kubernetes", toward_b, k=3)
    assert results[0][0]["id"] == "B" and results[0][1] == pytest.approx(1.0)  # first by meaning and by keyword


def test_rrf_fusion_counts_a_job_without_a_shared_word_as_unranked_by_keywords(small_index):
    toward_c = np.array([0.0, 0.1, 1.0], dtype=np.float32)
    scores = HybridSearch(small_index, fusion="rrf").scores("python", toward_c)
    semantic_only = (RRF_K + 1) / 2 / (RRF_K + 1)  # C: first by meaning, no word in common with the query
    assert scores[2] == pytest.approx(semantic_only)
    assert scores[0] == pytest.approx((1 / (RRF_K + 3) + 1 / (RRF_K + 1)) * (RRF_K + 1) / 2)  # A: third and first


def test_rrf_fusion_ignores_the_semantic_share(small_index):
    toward_c = np.array([0.0, 0.1, 1.0], dtype=np.float32)
    a = HybridSearch(small_index, semantic_share=0.1, fusion="rrf").scores("python", toward_c)
    b = HybridSearch(small_index, semantic_share=0.9, fusion="rrf").scores("python", toward_c)
    assert np.allclose(a, b)


def test_an_unknown_fusion_is_refused(small_index):
    with pytest.raises(ValueError, match="fusion must be one of"):
        HybridSearch(small_index, fusion="average")


def test_expand_aliases_adds_the_postings_name_for_another_spelling():
    assert expand_aliases("js developer") == "js developer javascript"
    assert expand_aliases("k8s and postgres admin") == "k8s and postgres admin postgresql kubernetes"
    assert expand_aliases("natural language processing research") == "natural language processing research nlp"


def test_expand_aliases_leaves_other_queries_alone():
    assert expand_aliases("kubernetes devops") == "kubernetes devops"
    assert expand_aliases("javascript and js") == "javascript and js"  # the name is already there
    assert expand_aliases("node.js backend") == "node.js backend"      # not the js alias
    assert expand_aliases("") == ""


def test_hybrid_keyword_side_finds_a_skill_by_its_alias(small_index):
    flat = np.array([0.5, 0.5, 0.5], dtype=np.float32)  # meaning cannot tell the jobs apart
    results = HybridSearch(small_index).search("k8s", flat, k=3)
    assert results[0][0]["id"] == "B" and results[0][1] > results[1][1]
