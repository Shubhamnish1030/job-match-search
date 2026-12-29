"""Hybrid search: mix the meaning score (embeddings) with the keyword score (BM25)."""
import numpy as np

from .data import job_text
from .index import top_k
from .keyword import BM25
from .match import ALIASES, has_skill

SEMANTIC_SHARE = 0.8  # the rest of the score comes from keywords
RRF_K = 60  # the usual constant: larger values flatten the gap between neighbouring ranks


def scale_to_unit(scores):
    """Stretch scores so the worst job gets 0 and the best gets 1.

    The two scores live on different scales (cosine similarity sits in a narrow
    band, BM25 has no upper limit), so they are put on the same one before mixing.
    If every job has the same score, nothing stands out and all get 0.
    """
    scores = np.asarray(scores, dtype=np.float32)
    if scores.size == 0:
        return scores
    low, high = scores.min(), scores.max()
    if high == low:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


def ranks_from_scores(scores, positive_only=False):
    """The 1-based rank of each item, 1 for the highest score; equal scores rank in the order given.

    With `positive_only`, an item whose score is not above zero gets None in
    place of a rank. BM25 gives 0 to a job that shares no word with the query,
    and such a job should count as not found, not as ranked last.
    """
    scores = np.asarray(scores, dtype=np.float32)
    ranks = [None] * len(scores)
    for rank, i in enumerate(np.argsort(-scores, kind="stable"), start=1):
        if positive_only and scores[i] <= 0:
            break  # sorted best first, so everything from here on is unranked too
        ranks[int(i)] = rank
    return ranks


def reciprocal_rank_fusion(rank_lists, k=RRF_K):
    """Fuse several rankings of the same items into one score per item, from 0 to 1.

    Each ranking gives an item 1 / (k + rank), or nothing where its rank is None,
    and the shares are added. Only the order in each ranking is used, so the
    rankings need no common scale. The sum is divided by its largest possible
    value: 1.0 means first in every ranking.
    """
    if not rank_lists:
        return np.zeros(0, dtype=np.float32)
    fused = np.zeros(len(rank_lists[0]), dtype=np.float32)
    for ranks in rank_lists:
        fused += np.array([0.0 if rank is None else 1.0 / (k + rank) for rank in ranks], dtype=np.float32)
    return fused * (k + 1) / len(rank_lists)


def expand_aliases(query):
    """The query with the postings' name added for each skill it spells another way.

    "js developer" becomes "js developer javascript". Keyword search matches
    exact words, and the postings say "javascript", so without this the short
    form finds nothing. A query that already uses the postings' name is left alone.
    """
    extra = [
        skill for skill, other_spellings in ALIASES.items()
        if not has_skill(query, skill) and any(has_skill(query, spelling) for spelling in other_spellings)
    ]
    return " ".join([query, *extra])


FUSIONS = ("weighted", "rrf")


class HybridSearch:
    """Semantic and keyword search over one index, fused into a single score from 0 to 1.

    fusion="weighted" scales both scores to 0..1 and mixes them by `semantic_share`.
    fusion="rrf" uses reciprocal rank fusion, which looks only at each job's rank
    in the two lists and has no weight to tune.
    """

    def __init__(self, index, semantic_share=SEMANTIC_SHARE, fusion="weighted"):
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, not {fusion!r}")
        self.index = index
        self.bm25 = BM25([job_text(j) for j in index.jobs])
        self.semantic_share = semantic_share
        self.fusion = fusion

    def scores(self, query, query_vector):
        """One fused score per job, from 0 to 1."""
        semantic = self.index.scores(query_vector)
        keyword = self.bm25.scores(expand_aliases(query))
        if self.fusion == "rrf":
            return reciprocal_rank_fusion([ranks_from_scores(semantic), ranks_from_scores(keyword, positive_only=True)])
        return self.semantic_share * scale_to_unit(semantic) + (1 - self.semantic_share) * scale_to_unit(keyword)

    def search(self, query, query_vector, k=5, allowed=None):
        """Top-k (job, score), the same shape JobIndex.search returns."""
        return top_k(self.index.jobs, self.scores(query, query_vector), k, allowed)
