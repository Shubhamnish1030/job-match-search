"""A tiny vector index: one matrix of job vectors, searched by cosine similarity."""
import hashlib
import zipfile

import numpy as np

from .data import job_text


def fingerprint(jobs):
    """A short code that changes whenever the text of any of these jobs changes."""
    text = "\n".join(job_text(j) for j in jobs)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def top_k(jobs, scores, k, allowed=None):
    """The k best (job, score) pairs, best first.

    `scores` holds one score per job, in the same order as `jobs`.
    `allowed` is an optional set of job ids to keep; other jobs are skipped.
    Jobs with equal scores stay in file order.
    """
    if k <= 0:
        return []
    order = np.argsort(-np.asarray(scores), kind="stable")
    results = []
    for i in order:
        job = jobs[i]
        if allowed is not None and job["id"] not in allowed:
            continue
        results.append((job, float(scores[i])))
        if len(results) == k:
            break
    return results


class JobIndex:
    """The jobs and one unit vector for each, row i of `vectors` belonging to `jobs[i]`."""

    def __init__(self, jobs, vectors):
        self.jobs = jobs
        self.vectors = np.asarray(vectors, dtype=np.float32)  # shape (n_jobs, dim)

    @classmethod
    def build(cls, jobs, embedder):
        """Embed every job and return a new index. This is the slow step."""
        vectors = embedder.embed_documents([job_text(j) for j in jobs])
        return cls(jobs, vectors)

    def save(self, path):
        """Write the vectors, job ids and fingerprint to an .npz file, so the next run can skip embedding."""
        # The fingerprint lets load() notice that a job was edited after the index was built.
        np.savez(
            path,
            vectors=self.vectors,
            ids=np.array([j["id"] for j in self.jobs]),
            fingerprint=np.array(fingerprint(self.jobs)),
        )

    @classmethod
    def load(cls, path, jobs):
        """Read an index saved by save(). Raises ValueError if it is damaged or no longer fits `jobs`."""
        try:
            saved = np.load(path)  # an .npz file is a zip archive of arrays
            ids = [str(i) for i in saved["ids"]]
            vectors = saved["vectors"]
        except (zipfile.BadZipFile, EOFError, KeyError, ValueError) as e:
            # an empty, cut-off or foreign file, for example after an interrupted save
            raise ValueError(f"index file {path} is damaged: rebuild it with `python -m jobmatch index`") from e
        by_id = {j["id"]: j for j in jobs}
        out_of_date = ValueError("index is out of date: rebuild it with `python -m jobmatch index`")
        if set(ids) != set(by_id):
            raise out_of_date  # a job was added or removed
        ordered = [by_id[i] for i in ids]
        if "fingerprint" not in saved.files or str(saved["fingerprint"]) != fingerprint(ordered):
            raise out_of_date  # a job's text was edited, so its saved vector is wrong
        return cls(ordered, vectors)

    def scores(self, query_vector):
        """Cosine similarity of the query against every job (vectors are unit length)."""
        return self.vectors @ np.asarray(query_vector, dtype=np.float32)

    def search(self, query_vector, k=5, allowed=None):
        """Top-k (job, score). `allowed` is an optional set of job ids to keep."""
        return top_k(self.jobs, self.scores(query_vector), k, allowed)

    def similar(self, job_id, k=5, allowed=None):
        """Top-k (job, score) most like the posting with this id, which itself is left out.

        Uses the vectors already in the index, so nothing is embedded.
        Raises KeyError if no job has the id.
        """
        row = next((i for i, job in enumerate(self.jobs) if job["id"] == job_id), None)
        if row is None:
            raise KeyError(job_id)
        others = {job["id"] for job in self.jobs if job["id"] != job_id}
        if allowed is not None:
            others &= set(allowed)
        return top_k(self.jobs, self.scores(self.vectors[row]), k, others)
