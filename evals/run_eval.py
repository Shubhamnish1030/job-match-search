"""Compare keyword search (BM25) with semantic search on a small labelled query set.

Metrics:
  recall@3 - share of queries where a relevant job is in the top 3
  MRR      - mean of 1/rank of the first relevant job (1.0 = always ranked first)

The first 8 queries reuse words from the postings; the other 16 are paraphrases
that describe the job without its keywords.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jobmatch.data import job_text, load_jobs  # noqa: E402
from jobmatch.embedder import Embedder  # noqa: E402
from jobmatch.index import JobIndex  # noqa: E402
from jobmatch.keyword import BM25  # noqa: E402

N_KEYWORD_QUERIES = 8


def metrics(rankings, queries, k=3):
    hits, reciprocal = 0, 0.0
    for ranked_ids, q in zip(rankings, queries):
        relevant = set(q["relevant"])
        if relevant & set(ranked_ids[:k]):
            hits += 1
        rank = next((i + 1 for i, job_id in enumerate(ranked_ids) if job_id in relevant), None)
        reciprocal += 1 / rank if rank else 0.0
    n = len(queries)
    return hits / n, reciprocal / n


def main():
    jobs = load_jobs()
    queries = json.loads((ROOT / "evals" / "queries.json").read_text())
    ids = [j["id"] for j in jobs]

    bm25 = BM25([job_text(j) for j in jobs])
    keyword_rankings = []
    for q in queries:
        scores = bm25.scores(q["query"])
        keyword_rankings.append([ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])])

    embedder = Embedder()
    index = JobIndex.build(jobs, embedder)
    semantic_rankings = [
        [job["id"] for job, _ in index.search(embedder.embed_query(q["query"]), k=len(jobs))]
        for q in queries
    ]

    groups = [
        ("keyword-style queries", slice(0, N_KEYWORD_QUERIES)),
        ("paraphrased queries", slice(N_KEYWORD_QUERIES, None)),
        ("all queries", slice(None)),
    ]
    print(f"{'':24}{'n':>4}  {'BM25 R@3':>9} {'BM25 MRR':>9}  {'Sem. R@3':>9} {'Sem. MRR':>9}")
    for name, part in groups:
        qs = queries[part]
        kr, km = metrics(keyword_rankings[part], qs)
        sr, sm = metrics(semantic_rankings[part], qs)
        print(f"{name:24}{len(qs):>4}  {kr:>9.2f} {km:>9.2f}  {sr:>9.2f} {sm:>9.2f}")


if __name__ == "__main__":
    main()
