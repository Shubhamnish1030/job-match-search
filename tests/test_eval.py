"""Tests for the eval's metrics. They do not load the embedding model."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("run_eval", Path(__file__).resolve().parent.parent / "evals" / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)

QUERIES = [{"relevant": ["A"]}, {"relevant": ["B", "C"]}, {"relevant": ["Z"]}, {"relevant": ["D"]}]
RANKINGS = [
    ["A", "x", "y", "w", "v"],  # first place
    ["x", "y", "C", "B", "v"],  # third place (the better of its two relevant jobs)
    ["x", "y", "w", "v", "u"],  # never found
    ["x", "y", "w", "v", "D"],  # fifth place
]


def test_first_relevant_rank():
    assert run_eval.first_relevant_rank(["x", "A"], ["A"]) == 2
    assert run_eval.first_relevant_rank(["x", "C", "B"], ["B", "C"]) == 2
    assert run_eval.first_relevant_rank(["x", "y"], ["A"]) is None
    assert run_eval.first_relevant_rank([], ["A"]) is None


def test_recall_grows_with_the_cutoff():
    recall, _ = run_eval.metrics(RANKINGS, QUERIES)
    assert recall == {1: 0.25, 3: 0.5, 5: 0.75}


def test_mrr_is_the_mean_of_one_over_rank():
    _, mrr = run_eval.metrics(RANKINGS, QUERIES)
    assert mrr == pytest.approx((1 + 1 / 3 + 0 + 1 / 5) / 4)


def test_custom_cutoffs():
    recall, _ = run_eval.metrics(RANKINGS, QUERIES, cutoffs=(2, 10))
    assert recall == {2: 0.25, 10: 0.75}


def test_a_perfect_ranking_scores_one_everywhere():
    recall, mrr = run_eval.metrics([["A"], ["B"]], [{"relevant": ["A"]}, {"relevant": ["B"]}])
    assert recall == {1: 1.0, 3: 1.0, 5: 1.0} and mrr == 1.0


def test_ranking_from_scores_orders_by_score_and_keeps_ties_in_file_order():
    assert run_eval.ranking_from_scores(["A", "B", "C", "D"], [1.0, 3.0, 1.0, 2.0]) == ["B", "D", "A", "C"]


def test_ranking_from_scores_leaves_out_jobs_that_scored_zero():
    assert run_eval.ranking_from_scores(["A", "B", "C"], [0.0, 2.0, 0.0]) == ["B"]
    assert run_eval.ranking_from_scores(["A", "B"], [0.0, 0.0]) == []


def test_a_job_with_no_matching_words_earns_no_credit():
    # "A" is relevant but shares no word with the query, so it must not count as rank 1
    ranking = run_eval.ranking_from_scores(["A", "B"], [0.0, 0.0])
    recall, mrr = run_eval.metrics([ranking], [{"relevant": ["A"]}])
    assert recall[5] == 0 and mrr == 0
