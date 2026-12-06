from embeddings import embed_chunks
from sentence_transformers import SentenceTransformer
import numpy as np

def semantic_srch(chunks: list[str], query:str, model, top_k: int=3)->list[dict]:
    if not chunks or top_k<=0:
        return []

    embedded_chunks = []
    query_embedding = embed_chunks([query], model)[0]
    chunk_embeddings = embed_chunks(chunks, model)

    for chunk, embedding in zip(chunks, chunk_embeddings):
        cos_similarity = float(np.dot(embedding, query_embedding))
        embedded_chunks.append({"text": chunk, "score": cos_similarity})

    embedded_chunks.sort(
        key = lambda embedded_chunks: embedded_chunks["score"],
        reverse = True
    )

    return embedded_chunks[:top_k]

def main():
    chunks = [
        "The patient received treatment.",
        "The clinical trial lasted six weeks.",
        "The basketball team won the championship."
    ]

    query = "What healthcare was provided to the patient?"

    model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    results = semantic_srch(chunks, query, model, top_k=2)

    for result in results:
        print(result["text"], result["score"])


if __name__ == "__main__":
    main()
