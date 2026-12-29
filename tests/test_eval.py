"""Tests for the eval's metrics. They do not load the embedding model."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

from fakes import FakeEmbedder
from jobmatch.data import job_text, load_jobs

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


def test_ndcg_is_one_for_an_ideal_order_and_zero_when_nothing_relevant_is_in_the_top_k():
    assert run_eval.ndcg_at_k(["A", "x", "y"], ["A"]) == 1.0
    assert run_eval.ndcg_at_k(["B", "C", "x"], ["B", "C"]) == pytest.approx(1.0)
    assert run_eval.ndcg_at_k(["x", "y", "z"], ["A"]) == 0.0
    assert run_eval.ndcg_at_k(["x", "y", "A"], ["A"], k=2) == 0.0  # found, but below the cutoff
    assert run_eval.ndcg_at_k([], ["A"]) == 0.0


def test_ndcg_discounts_a_relevant_job_by_the_log_of_its_rank():
    assert run_eval.ndcg_at_k(["x", "A"], ["A"]) == pytest.approx(1 / math.log2(3))
    assert run_eval.ndcg_at_k(["x", "y", "A"], ["A"]) == pytest.approx(1 / math.log2(4))


def test_ndcg_rewards_finding_every_relevant_job_where_mrr_does_not():
    queries = [{"relevant": ["B", "C"]}]
    both, one = [["B", "C", "x"]], [["B", "x", "y"]]
    assert run_eval.metrics(both, queries)[1] == run_eval.metrics(one, queries)[1] == 1.0  # MRR cannot tell them apart
    assert run_eval.mean_ndcg(both, queries) == pytest.approx(1.0)
    assert run_eval.mean_ndcg(one, queries) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_ndcg_ideal_is_capped_at_k_relevant_jobs():
    assert run_eval.ndcg_at_k(["A", "B"], ["A", "B", "C"], k=2) == pytest.approx(1.0)


def test_mean_ndcg_averages_over_the_queries():
    assert run_eval.mean_ndcg(RANKINGS, QUERIES) == pytest.approx(
        (1 + (1 / math.log2(4) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)) + 0 + 1 / math.log2(6)) / 4)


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


def test_missed_queries_lists_the_ones_outside_the_top_k():
    queries = [{"query": q, **labels} for q, labels in zip(["first", "third", "never", "fifth"], QUERIES)]
    assert run_eval.missed_queries(RANKINGS, queries, k=3) == [("never", None), ("fifth", 5)]
    assert run_eval.missed_queries(RANKINGS, queries, k=1) == [("third", 3), ("never", None), ("fifth", 5)]
    assert run_eval.missed_queries(RANKINGS, queries, k=5) == [("never", None)]


def test_rows_with_style_picks_queries_by_label_not_by_position():
    queries = [{"style": "paraphrase"}, {"style": "keyword"}, {"style": "paraphrase"}, {"style": "keyword"}]
    assert run_eval.rows_with_style(queries, "keyword") == [1, 3]
    assert run_eval.rows_with_style(queries, "paraphrase") == [0, 2]


def test_summary_groups_the_queries_and_their_rankings_by_row():
    queries = [{"relevant": ["A"]}, {"relevant": ["B"]}, {"relevant": ["C"]}]
    rankings = [["A"], ["x"], ["C"]]
    rows = run_eval.summary([("odd ones", [0, 2]), ("middle", [1])], [("m", rankings)], queries)
    assert [(r["queries"], r["n"], r["recall@1"]) for r in rows] == [("odd ones", 2, 1.0), ("middle", 1, 0.0)]


@pytest.fixture
def run_main(monkeypatch, capsys):
    """Run the eval script with the fake embedder and return what it printed."""
    monkeypatch.setattr(run_eval, "Embedder", lambda: FakeEmbedder([job_text(j) for j in load_jobs()]))

    def call(*argv):
        run_eval.main(list(argv))
        return capsys.readouterr().out

    return call


def test_main_prints_one_row_per_method_and_group(run_main):
    lines = run_main().splitlines()
    assert len(lines) == 1 + 3 * 4  # the header, then four methods for each of three groups
    assert lines[0].split() == ["n", "method", "R@1", "R@3", "R@5", "MRR", "nDCG@5"]
    assert [line.split()[-6] for line in lines[1:5]] == ["BM25", "semantic", "hybrid", "hybrid-rrf"]


def test_misses_option_adds_a_list_for_each_method(run_main):
    plain = run_main()
    with_misses = run_main("--misses")
    assert with_misses.startswith(plain)  # the table is unchanged
    extra = with_misses[len(plain):]
    for method in ("BM25", "semantic", "hybrid", "hybrid-rrf"):
        assert f"\n{method}: " in extra
    assert "queries have no relevant job in the top 3" in extra
    # BM25 cannot find this paraphrase: it shares no word with the posting
    assert "not found  study genes with code" in extra


def test_json_option_prints_the_same_numbers_as_the_table(run_main):
    table_rows = [line.split() for line in run_main().splitlines()[1:]]
    rows = json.loads(run_main("--json"))
    assert len(rows) == len(table_rows) == 12
    assert set(rows[0]) == {"queries", "n", "method", "recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"}
    shipped = json.loads(run_eval.DEFAULT_QUERIES.read_text(encoding="utf-8"))
    assert rows[0]["queries"] == "keyword-style queries"
    assert rows[0]["n"] == sum(q["style"] == "keyword" for q in shipped)
    assert rows[-1]["queries"] == "all queries" and rows[-1]["n"] == len(shipped)
    assert [row["method"] for row in rows[:4]] == ["BM25", "semantic", "hybrid", "hybrid-rrf"]
    for row, cells in zip(rows, table_rows):
        printed = [float(cell) for cell in cells[-5:]]  # R@1, R@3, R@5, MRR and nDCG@5 as the table shows them
        numbers = [row["recall@1"], row["recall@3"], row["recall@5"], row["mrr"], row["ndcg@5"]]
        assert numbers == pytest.approx(printed, abs=0.0051)  # the table rounds to two places; 0.125 may print as 0.12


def test_json_and_misses_cannot_be_combined(run_main):
    with pytest.raises(SystemExit):
        run_main("--json", "--misses")


def test_queries_option_runs_a_file_of_your_own(run_main, tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps([
        {"query": "kubernetes go controllers", "style": "keyword", "relevant": ["J24"]},
        {"query": "solidity ethereum", "style": "keyword", "relevant": ["J31"]},
    ]), encoding="utf-8")
    rows = json.loads(run_main("--queries", str(path), "--json"))
    assert {row["queries"] for row in rows} == {"keyword-style queries", "all queries"}  # no empty paraphrase group
    assert all(row["n"] == 2 for row in rows)
    assert all(row["recall@1"] == 1.0 for row in rows if row["method"] == "BM25")


@pytest.mark.parametrize("content, reason", [
    ("not json", "it is not valid JSON"),
    ("[]", "it must hold a non-empty list of queries"),
    ('[{"style": "keyword", "relevant": ["J01"]}]', 'entry 1 has no "query" text'),
    ('[{"query": "x", "style": "fuzzy", "relevant": ["J01"]}]', 'entry 1 needs a "style" of keyword or paraphrase'),
    ('[{"query": "x", "style": "keyword", "relevant": []}]', 'entry 1 needs a non-empty "relevant" list'),
    ('[{"query": "x", "style": "keyword", "relevant": ["J01"]}, {"query": "y", "style": "keyword", "relevant": ["J999"]}]',
     "entry 2 names jobs that do not exist: J999"),
])
def test_load_queries_says_what_is_wrong_with_a_file(tmp_path, content, reason):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        run_eval.load_queries(path, {"J01"})
    assert str(error.value).startswith(reason)


def test_queries_option_exits_with_the_reason_for_a_bad_or_missing_file(run_main, tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        run_main("--queries", str(tmp_path / "missing.json"))
    assert str(exit_info.value.code).startswith("Could not use ")


def test_the_shipped_query_file_passes_the_same_check():
    queries = run_eval.load_queries(run_eval.DEFAULT_QUERIES, {job["id"] for job in load_jobs()})
    assert len(queries) >= 30
