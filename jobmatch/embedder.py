"""Text -> vector. Wraps a small local embedding model (no API key needed)."""
import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384 dimensions, ~130 MB, runs on CPU


def normalize(vectors):
    """Scale each row to length 1 so a dot product equals cosine similarity."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class Embedder:
    def __init__(self, model_name=MODEL_NAME):
        from fastembed import TextEmbedding  # imported here so tests don't need it

        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts):
        return normalize(list(self.model.embed(list(texts))))

    def embed_query(self, text):
        # bge models expect a short instruction in front of search queries;
        # query_embed adds it.
        return normalize(list(self.model.query_embed([text])))[0]
