"""Hybrid search: mix the meaning score (embeddings) with the keyword score (BM25)."""
import numpy as np

from .data import job_text
from .keyword import BM25

SEMANTIC_SHARE = 0.8  # the rest of the score comes from keywords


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


class HybridSearch:
    def __init__(self, index, semantic_share=SEMANTIC_SHARE):
        self.index = index
        self.bm25 = BM25([job_text(j) for j in index.jobs])
        self.semantic_share = semantic_share

    def scores(self, query, query_vector):
        """One score per job, from 0 to 1: both scores scaled, weighted and added."""
        semantic = scale_to_unit(self.index.scores(query_vector))
        keyword = scale_to_unit(self.bm25.scores(query))
        return self.semantic_share * semantic + (1 - self.semantic_share) * keyword

    def search(self, query, query_vector, k=5, allowed=None):
        """Top-k (job, score), the same shape JobIndex.search returns."""
        scores = self.scores(query, query_vector)
        results = []
        for i in np.argsort(-scores, kind="stable"):
            job = self.index.jobs[i]
            if allowed is not None and job["id"] not in allowed:
                continue
            results.append((job, float(scores[i])))
            if len(results) == k:
                break
        return results
