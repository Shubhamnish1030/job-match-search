"""Tests for diversified (MMR) results. Vectors are written by hand, so no model is needed."""
import numpy as np
import pytest

from jobmatch.diversify import diversity_pool, mmr
from jobmatch.embedder import normalize
from jobmatch.index import JobIndex

JOBS = [{"id": name} for name in "ABCD"]
# A and B are near-copies, C points elsewhere, D is between
VECTORS = normalize([[1.0, 0.0, 0.0], [0.99, 0.1, 0.0], [0.0, 1.0, 0.0], [0.6, 0.6, 0.5]])
RESULTS = [(JOBS[0], 0.90), (JOBS[1], 0.88), (JOBS[3], 0.70), (JOBS[2], 0.60)]  # best first


@pytest.fixture
def index():
    return JobIndex(JOBS, VECTORS)


def _ids(results):
    return [job["id"] for job, _ in results]


def test_no_diversity_keeps_the_plain_order(index):
    assert mmr(RESULTS, index, k=3, diversity=0) == RESULTS[:3]


def test_a_near_copy_of_the_first_pick_is_pushed_down(index):
    assert _ids(mmr(RESULTS, index, k=4, diversity=0.5)) == ["A", "C", "D", "B"]


def test_the_most_relevant_result_always_comes_first(index):
    for diversity in (0, 0.3, 0.7, 1):
        assert _ids(mmr(RESULTS, index, k=2, diversity=diversity))[0] == "A"


def test_full_diversity_picks_the_job_least_like_those_already_picked(index):
    assert _ids(mmr(RESULTS, index, k=2, diversity=1)) == ["A", "C"]


def test_scores_are_returned_unchanged(index):
    picked = mmr(RESULTS, index, k=4, diversity=0.5)
    assert sorted(picked, key=lambda r: -r[1]) == RESULTS
    assert dict((job["id"], score) for job, score in picked)["B"] == 0.88


def test_k_larger_than_the_results_returns_them_all_and_k_of_zero_none(index):
    assert len(mmr(RESULTS, index, k=10, diversity=0.5)) == 4
    assert mmr(RESULTS, index, k=0, diversity=0.5) == []
    assert mmr([], index, k=3) == []


@pytest.mark.parametrize("diversity", [-0.1, 1.5])
def test_diversity_outside_zero_to_one_is_refused(index, diversity):
    with pytest.raises(ValueError, match="diversity must be between 0 and 1"):
        mmr(RESULTS, index, diversity=diversity)


def test_diversity_pool_is_four_times_k_and_at_least_ten():
    assert [diversity_pool(k) for k in (1, 2, 3, 5, 50)] == [10, 10, 12, 20, 200]
