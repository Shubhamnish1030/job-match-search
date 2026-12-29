"""Diversified results: avoid filling the top of the list with near-copies of one posting."""
import numpy as np


def diversity_pool(k):
    """How many of the most relevant jobs to choose from when k diversified results are wanted.

    Choosing from every job lets ones with little to do with the query in, only
    because they resemble nothing else. Four times k, and at least ten, keeps
    the choice among jobs that are relevant to begin with.
    """
    return max(4 * k, 10)


def mmr(results, index, k=5, diversity=0.3):
    """Pick k of the (job, score) results by maximal marginal relevance, in the order picked.

    The first pick is the best result. Each later pick is the one with the highest
        (1 - diversity) * its score  -  diversity * its similarity to the nearest job already picked
    so a posting much like one already shown has to be clearly more relevant to
    get in. diversity=0 keeps the plain order; 1 ignores relevance after the
    first pick. Scores are returned unchanged, so they may no longer be sorted.
    """
    if not 0 <= diversity <= 1:
        raise ValueError(f"diversity must be between 0 and 1, not {diversity}")
    row_of = {job["id"]: row for row, job in enumerate(index.jobs)}
    remaining = list(results)
    picked = []
    nearest = {}  # job id -> similarity to the closest job picked so far
    while remaining and len(picked) < k:
        def value(result):
            job, score = result
            return (1 - diversity) * score - diversity * nearest.get(job["id"], 0.0)

        best = max(remaining, key=value)  # max keeps the earlier (more relevant) one on a tie
        remaining.remove(best)
        picked.append(best)
        best_vector = index.vectors[row_of[best[0]["id"]]]
        for job, _ in remaining:
            similarity = float(np.dot(index.vectors[row_of[job["id"]]], best_vector))
            nearest[job["id"]] = max(nearest.get(job["id"], -1.0), similarity)
    return picked
