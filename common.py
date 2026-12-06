"""Shared by the ingest scripts: ONE embedding model per process, loaded only when
there is something new to embed (loading it takes 10-20 seconds)."""
_embedder = None


def embed(texts):
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("intfloat/multilingual-e5-base")
    return _embedder.encode(texts, normalize_embeddings=True).tolist()
