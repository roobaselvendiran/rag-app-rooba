"""Local embedding model wrapper (sentence-transformers).

Runs fully locally — no API calls, no extra API key needed. Model weights
download once (~80MB for the default all-MiniLM-L6-v2) and are cached.
"""
from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_embedder(model_name: str) -> SentenceTransformer:
    """Load (and cache) the embedding model. Cached so it's only loaded once."""
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model_name: str) -> list[list[float]]:
    """Embed a batch of texts. Returns a list of vectors (as plain lists)."""
    model = get_embedder(model_name)
    vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return vectors.tolist()
