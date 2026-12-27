"""Compare keyword search (BM25), semantic search and a hybrid of the two on a small labelled query set.

Metrics:
  recall@k - share of queries where a relevant job is in the top k (k = 1, 3, 5)
  MRR      - mean of 1/rank of the first relevant job (1.0 = always ranked first)

The first 8 queries reuse words from the postings; the rest are paraphrases
that describe the job without its keywords.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobmatch.data import job_text, load_jobs  # noqa: E402
from jobmatch.embedder import Embedder  # noqa: E402
from jobmatch.hybrid import HybridSearch  # noqa: E402
from jobmatch.index import JobIndex  # noqa: E402
from jobmatch.keyword import BM25  # noqa: E402

N_KEYWORD_QUERIES = 8
CUTOFFS = (1, 3, 5)


def first_relevant_rank(ranked_ids, relevant):
    """1-based position of the first relevant job, or None if there is none."""
    relevant = set(relevant)
    return next((i + 1 for i, job_id in enumerate(ranked_ids) if job_id in relevant), None)


def ranking_from_scores(ids, scores):
    """Ids from best to worst score. A score of zero means "not found", so those are left out."""
    order = sorted(range(len(ids)), key=lambda i: -scores[i])
    return [ids[i] for i in order if scores[i] > 0]


def metrics(rankings, queries, cutoffs=CUTOFFS):
    """Returns ({k: recall@k}, MRR) over the queries."""
    ranks = [first_relevant_rank(ranked_ids, q["relevant"]) for ranked_ids, q in zip(rankings, queries)]
    n = len(queries)
    recall = {k: sum(1 for r in ranks if r and r <= k) / n for k in cutoffs}
    mrr = sum(1 / r for r in ranks if r) / n
    return recall, mrr


def main():
    jobs = load_jobs()
    queries = json.loads((ROOT / "evals" / "queries.json").read_text())
    ids = [j["id"] for j in jobs]

    bm25 = BM25([job_text(j) for j in jobs])
    keyword_rankings = [ranking_from_scores(ids, bm25.scores(q["query"])) for q in queries]

    embedder = Embedder()
    index = JobIndex.build(jobs, embedder)
    hybrid = HybridSearch(index)
    semantic_rankings, hybrid_rankings = [], []
    for q in queries:
        vector = embedder.embed_query(q["query"])
        semantic_rankings.append([job["id"] for job, _ in index.search(vector, k=len(jobs))])
        hybrid_rankings.append([job["id"] for job, _ in hybrid.search(q["query"], vector, k=len(jobs))])

    groups = [
        ("keyword-style queries", slice(0, N_KEYWORD_QUERIES)),
        ("paraphrased queries", slice(N_KEYWORD_QUERIES, None)),
        ("all queries", slice(None)),
    ]
    methods = [("BM25", keyword_rankings), ("semantic", semantic_rankings), ("hybrid", hybrid_rankings)]
    print(f"{'':24}{'n':>4}  {'method':10}" + "".join(f"{'R@' + str(k):>6}" for k in CUTOFFS) + f"{'MRR':>6}")
    for name, part in groups:
        qs = queries[part]
        for i, (method, rankings) in enumerate(methods):
            recall, mrr = metrics(rankings[part], qs)
            label, n = (name, len(qs)) if i == 0 else ("", "")
            print(f"{label:24}{n:>4}  {method:10}" + "".join(f"{recall[k]:>6.2f}" for k in CUTOFFS) + f"{mrr:>6.2f}")


if __name__ == "__main__":
    main()
