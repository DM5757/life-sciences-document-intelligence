from typing import Any


def embed_chunks(chunks: list[str], model: Any) -> list[list[float]]:
    """Encode text chunks into normalized embedding vectors."""
    if not chunks:
        return []
    embeddings = model.encode(chunks, normalize_embeddings=True)
    return embeddings.tolist()
