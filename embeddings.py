from sentence_transformers import SentenceTransformer

# MODEL_NAME = "BAAI/bge-small-en-v1.5"

# model = SentenceTransformer(MODEL_NAME)

def embed_chunks(chunks: list[str], model)-> list[list[float]]:
    if not chunks:
        return []
    embeddings = model.encode(
        chunks,
        normalize_embeddings = True
    )

    return embeddings.tolist()

def main():
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    chunks = [
        "The patient received treatment.",
        "The clinical trial lasted six weeks.",
        "The basketball team won the championship."
    ]

    vectors = embed_chunks(chunks, model)

    print(len(vectors))
    print(len(vectors[0]))
    print(vectors[0][:5])
    print(embed_chunks([], model))

if __name__ == "__main__":
    main()
