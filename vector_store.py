from typing import Any
from uuid import uuid4

from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from config import get_settings
from embeddings import embed_chunks


def create_vector_store(client: Any, collection_name: str | None = None) -> Any:
    settings = get_settings()
    name = collection_name or settings.collection_name

    if not client.collection_exists(collection_name=name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=settings.embedding_dim,
                distance=Distance.COSINE,
            ),
        )

    return client


def _document_filter(document_id: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(
                key="document_id",
                match=MatchValue(value=document_id),
            )
        ]
    )


def document_exists(
    client: Any,
    document_id: str,
    collection_name: str | None = None,
) -> bool:
    settings = get_settings()
    name = collection_name or settings.collection_name
    points, _ = client.scroll(
        collection_name=name,
        scroll_filter=_document_filter(document_id),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return bool(points)


def store_chunks(
    document_id: str,
    chunks: list[dict],
    client: Any,
    embeddings: list[list[float]],
    filename: str,
    collection_name: str | None = None,
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings must have the same length")
    if not chunks:
        return

    settings = get_settings()
    name = collection_name or settings.collection_name
    points = []
    for i, chunk in enumerate(chunks):
        points.append(
            PointStruct(
                id=str(uuid4()),
                vector=embeddings[i],
                payload={
                    "document_id": document_id,
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "filename": filename,
                },
            )
        )

    client.upsert(collection_name=name, points=points)


def search_chunks(
    client: Any,
    query: str,
    model: Any,
    top_k: int = 3,
    document_id: str | None = None,
    collection_name: str | None = None,
) -> list[dict]:
    if not query.strip() or top_k <= 0:
        return []

    settings = get_settings()
    name = collection_name or settings.collection_name
    query_emb = embed_chunks([query], model)[0]
    query_filter = _document_filter(document_id) if document_id else None

    response = client.query_points(
        collection_name=name,
        query=query_emb,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True,
    )

    results: list[dict] = []
    for point in response.points:
        payload = point.payload or {}
        results.append(
            {
                "id": point.id,
                "document_id": payload.get("document_id"),
                "text": payload.get("text"),
                "score": point.score,
                "filename": payload.get("filename"),
                "page": payload.get("page"),
                "chunk_index": payload.get("chunk_index"),
            }
        )
    return results


def list_documents(client: Any, collection_name: str | None = None) -> list[dict]:
    settings = get_settings()
    name = collection_name or settings.collection_name
    documents: dict[str, dict] = {}
    next_offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=name,
            limit=100,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("document_id")
            if not doc_id:
                continue
            if doc_id not in documents:
                documents[doc_id] = {
                    "document_id": doc_id,
                    "filename": payload.get("filename"),
                    "chunk_count": 0,
                }
            documents[doc_id]["chunk_count"] += 1

        if next_offset is None:
            break

    return sorted(documents.values(), key=lambda item: item["document_id"])


def get_document(
    client: Any,
    document_id: str,
    collection_name: str | None = None,
) -> dict | None:
    settings = get_settings()
    name = collection_name or settings.collection_name
    points, _ = client.scroll(
        collection_name=name,
        scroll_filter=_document_filter(document_id),
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    if not points:
        return None

    count = client.count(
        collection_name=name,
        count_filter=_document_filter(document_id),
        exact=True,
    ).count
    payload = points[0].payload or {}
    return {
        "document_id": document_id,
        "filename": payload.get("filename"),
        "chunk_count": count,
    }


def delete_document(
    client: Any,
    document_id: str,
    collection_name: str | None = None,
) -> int:
    settings = get_settings()
    name = collection_name or settings.collection_name
    count = client.count(
        collection_name=name,
        count_filter=_document_filter(document_id),
        exact=True,
    ).count
    if count == 0:
        return 0

    client.delete(
        collection_name=name,
        points_selector=_document_filter(document_id),
    )
    return count
