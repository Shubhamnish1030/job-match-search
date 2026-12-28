"""Stand-ins used by the tests so they never load the real embedding model."""
import numpy as np

from jobmatch.embedder import normalize
from jobmatch.keyword import tokenize


class FakeEmbedder:
    """Bag-of-words vectors: texts that share words get a high cosine similarity."""

    def __init__(self, texts):
        words = sorted({w for t in texts for w in tokenize(t)})
        self.vocab = {w: i for i, w in enumerate(words)}

    def _vector(self, text):
        v = np.zeros(len(self.vocab) + 1, dtype=np.float32)
        for w in tokenize(text):
            v[self.vocab.get(w, len(self.vocab))] += 1
        return v

    def embed_documents(self, texts):
        return normalize([self._vector(t) for t in texts])

    def embed_query(self, text):
        return normalize([self._vector(text)])[0]
