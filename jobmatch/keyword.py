"""BM25 keyword search. Used as the baseline that semantic search is compared to."""
import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9+#./]+")


def tokenize(text):
    """Lowercase words of the text. Keeps + # . / inside a word, so 'c++', 'node.js' and 'ci/cd' stay whole."""
    return [t.strip("./") for t in TOKEN.findall(text.lower()) if t.strip("./")]


class BM25:
    """Scores documents against a query by the words they share.

    A word counts for more when few documents contain it (idf), and a long
    document needs more repeats of a word than a short one to score the same.
    """

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        n = len(self.docs)
        df = Counter(term for d in self.docs for term in d)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query):
        """One score per document, in the order they were given. 0.0 means no shared word."""
        out = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for term in tokenize(query):
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                    score += self.idf[term] * tf * (self.k1 + 1) / norm
            out.append(score)
        return out
