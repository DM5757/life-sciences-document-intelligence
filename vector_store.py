from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue
from embeddings import embed_chunks
from sentence_transformers import SentenceTransformer
from uuid import uuid4
from document_identity import calculate_document_id


def create_vector_store(client):
    if client.collection_exists(collection_name="medical_documents"):
        return client

    client.create_collection(
        collection_name="medical_documents",
        vectors_config=VectorParams(
            size=384,
            distance=Distance.COSINE
        )
    )

    return client
    
def document_exists(client, document_id :str)->bool:

    document_filter = Filter(
        must = [
            FieldCondition(
                key = "document_id",
                match = MatchValue(value=document_id)
            )
        ]
    )
    
    points, _ = client.scroll(
        collection_name = "medical_documents",
        scroll_filter = document_filter,
        limit = 1,
        with_payload = False,
        with_vectors = False
    )
    
    return bool(points)

def store_chunks(document_id: str, chunks: list[dict], client, embeddings: list[list[float]], filename: str)->None:

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have the same length")

    if not chunks:
        return

    points = []

    for i, chunk in enumerate(chunks):
        point_id = str(uuid4())
        point = PointStruct(
            id=point_id,
            vector=embeddings[i],
            payload={"document_id": document_id, "text" : chunk["text"], "page" : chunk["page"], "chunk_index" : chunk["chunk_index"], "filename" : filename}
        )

        points.append(point)

    client.upsert(
        collection_name="medical_documents",
        points=points
    )

def search_chunks(client, query: str, model, top_k: int=3)-> list[dict]:
    if not query.strip() or top_k<=0:
        return []
    query_emb = embed_chunks([query], model)[0]
    response = client.query_points(
        collection_name = "medical_documents",
        query = query_emb,
        limit = top_k,
        with_payload=True
    )

    result = []

    for point in response.points:
        result.append({
            "id": point.id,
            "text": point.payload["text"],
            "score": point.score,
            "filename": point.payload.get("filename"),
            "page": point.payload.get("page"),
            "chunk_index": point.payload.get("chunk_index")
        })

    return result

def main():
    client = QdrantClient(path="./qdrant_data")

    try:
        create_vector_store(client)

        model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        test_chunks = [
            {
                "page": 1,
                "chunk_index": 0,
                "text": "The patient received treatment."
            },
            {
                "page": 2,
                "chunk_index": 1,
                "text": "The clinical trial lasted six weeks."
            }
        ]

        test_texts = [chunk["text"] for chunk in test_chunks]
        embeddings = embed_chunks(test_texts, model)

        content = "\n".join(test_texts).encode("utf-8")
        document_id = calculate_document_id(content)

        store_chunks(
            document_id,
            test_chunks,
            client,
            embeddings,
            "research.pdf"
        )

    finally:
        client.close()

if __name__ == "__main__":
    main()
