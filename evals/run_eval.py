"""Compare keyword search (BM25), semantic search and a hybrid of the two on a small labelled query set.

"hybrid" mixes the two scores 80/20; "hybrid-rrf" fuses the two rankings by
position (reciprocal rank fusion) and has no weight to tune.

Metrics:
  recall@k - share of queries where a relevant job is in the top k (k = 1, 3, 5)
  MRR      - mean of 1/rank of the first relevant job (1.0 = always ranked first)
  nDCG@5   - how close the top 5 is to the ideal order; unlike the two above it
             rewards finding every relevant job, not only the first one

The first 8 queries reuse words from the postings; the rest are paraphrases
that describe the job without its keywords.

Add --misses to also list the queries each method gets wrong,
or --json to get the numbers as JSON instead of a table.
"""
import argparse
import json
import math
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
NDCG_CUTOFF = 5
MISS_CUTOFF = 3  # --misses lists queries with no relevant job in the top 3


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


def ndcg_at_k(ranked_ids, relevant, k=NDCG_CUTOFF):
    """Normalised discounted cumulative gain of one ranking, from 0 to 1.

    A relevant job at rank r adds 1 / log2(r + 1), so one near the top counts
    for more. The sum over the top k is divided by the best sum possible, which
    is every relevant job (or k of them) placed first.
    """
    relevant = set(relevant)
    if not relevant or k <= 0:
        return 0.0
    gain = sum(1 / math.log2(rank + 1) for rank, job_id in enumerate(ranked_ids[:k], start=1) if job_id in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return gain / ideal


def mean_ndcg(rankings, queries, k=NDCG_CUTOFF):
    """nDCG@k averaged over the queries."""
    return sum(ndcg_at_k(ranked_ids, q["relevant"], k) for ranked_ids, q in zip(rankings, queries)) / len(queries)


def missed_queries(rankings, queries, k=MISS_CUTOFF):
    """(query text, rank) for each query with no relevant job in the top k.

    The rank is where the first relevant job did turn up, or None if it never did.
    """
    missed = []
    for ranked_ids, q in zip(rankings, queries):
        rank = first_relevant_rank(ranked_ids, q["relevant"])
        if rank is None or rank > k:
            missed.append((q["query"], rank))
    return missed


def print_misses(methods, queries):
    for method, rankings in methods:
        missed = missed_queries(rankings, queries)
        print(f"\n{method}: {len(missed)} of {len(queries)} queries have no relevant job in the top {MISS_CUTOFF}")
        for query, rank in missed:
            where = "not found" if rank is None else f"rank {rank}"
            print(f"  {where:>9}  {query}")


def summary(groups, methods, queries):
    """The numbers of the table as plain lists and dicts, ready for json.dumps."""
    out = []
    for name, part in groups:
        qs = queries[part]
        for method, rankings in methods:
            recall, mrr = metrics(rankings[part], qs)
            row = {"queries": name, "n": len(qs), "method": method}
            for k in CUTOFFS:
                row[f"recall@{k}"] = round(recall[k], 4)
            row["mrr"] = round(mrr, 4)
            row[f"ndcg@{NDCG_CUTOFF}"] = round(mean_ndcg(rankings[part], qs), 4)
            out.append(row)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare BM25, semantic and hybrid search on the labelled queries.")
    output = parser.add_mutually_exclusive_group()  # one or the other, not both
    output.add_argument("--misses", action="store_true",
                        help=f"also list the queries where a method has no relevant job in the top {MISS_CUTOFF}")
    output.add_argument("--json", action="store_true",
                        help="print the numbers as a JSON list instead of a table")
    args = parser.parse_args(argv)

    jobs = load_jobs()
    queries = json.loads((ROOT / "evals" / "queries.json").read_text())
    ids = [j["id"] for j in jobs]

    bm25 = BM25([job_text(j) for j in jobs])
    keyword_rankings = [ranking_from_scores(ids, bm25.scores(q["query"])) for q in queries]

    embedder = Embedder()
    index = JobIndex.build(jobs, embedder)
    hybrid = HybridSearch(index)
    hybrid_rrf = HybridSearch(index, fusion="rrf")
    semantic_rankings, hybrid_rankings, rrf_rankings = [], [], []
    for q in queries:
        vector = embedder.embed_query(q["query"])
        semantic_rankings.append([job["id"] for job, _ in index.search(vector, k=len(jobs))])
        hybrid_rankings.append([job["id"] for job, _ in hybrid.search(q["query"], vector, k=len(jobs))])
        rrf_rankings.append([job["id"] for job, _ in hybrid_rrf.search(q["query"], vector, k=len(jobs))])

    groups = [
        ("keyword-style queries", slice(0, N_KEYWORD_QUERIES)),
        ("paraphrased queries", slice(N_KEYWORD_QUERIES, None)),
        ("all queries", slice(None)),
    ]
    methods = [("BM25", keyword_rankings), ("semantic", semantic_rankings),
               ("hybrid", hybrid_rankings), ("hybrid-rrf", rrf_rankings)]
    if args.json:
        print(json.dumps(summary(groups, methods, queries), indent=2))
        return
    print(f"{'':24}{'n':>4}  {'method':10}" + "".join(f"{'R@' + str(k):>6}" for k in CUTOFFS) + f"{'MRR':>6}{'nDCG@' + str(NDCG_CUTOFF):>8}")
    for name, part in groups:
        qs = queries[part]
        for i, (method, rankings) in enumerate(methods):
            recall, mrr = metrics(rankings[part], qs)
            label, n = (name, len(qs)) if i == 0 else ("", "")
            ndcg = mean_ndcg(rankings[part], qs)
            print(f"{label:24}{n:>4}  {method:10}" + "".join(f"{recall[k]:>6.2f}" for k in CUTOFFS)
                  + f"{mrr:>6.2f}{ndcg:>8.2f}")
    if args.misses:
        print_misses(methods, queries)

if __name__ == "__main__":
    main()
