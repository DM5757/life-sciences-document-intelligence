from unittest.mock import Mock

from vector_store import (
    document_exists,
    list_documents,
    search_chunks,
    store_chunks,
)

HASH = "7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069"


def test_document_exists():
    client = Mock()
    client.scroll.return_value = ([Mock()], None)

    result = document_exists(client, HASH)

    assert result is True
    client.scroll.assert_called_once()
    kwargs = client.scroll.call_args.kwargs
    document_filter = kwargs["scroll_filter"]

    assert kwargs["collection_name"] == "medical_documents"
    assert kwargs["limit"] == 1
    assert kwargs["with_payload"] is False
    assert kwargs["with_vectors"] is False
    assert document_filter.must[0].key == "document_id"
    assert document_filter.must[0].match.value == HASH


def test_document_not_exists():
    client = Mock()
    client.scroll.return_value = ([], None)

    result = document_exists(client, HASH)

    assert result is False
    client.scroll.assert_called_once()


def test_store_chunks_payload_includes_document_id():
    client = Mock()
    chunks = [{"page": 1, "chunk_index": 0, "text": "patient treatment"}]
    embeddings = [[0.1, 0.2, 0.3]]

    store_chunks(HASH, chunks, client, embeddings, "research.txt")

    client.upsert.assert_called_once()
    points = client.upsert.call_args.kwargs["points"]
    assert len(points) == 1
    assert points[0].payload["document_id"] == HASH
    assert points[0].payload["filename"] == "research.txt"
    assert points[0].payload["text"] == "patient treatment"
    assert points[0].payload["page"] == 1
    assert points[0].payload["chunk_index"] == 0


def test_search_chunks_applies_document_filter(monkeypatch):
    client = Mock()
    point = Mock()
    point.id = "point-1"
    point.score = 0.91
    point.payload = {
        "document_id": HASH,
        "text": "patient treatment",
        "filename": "research.txt",
        "page": 1,
        "chunk_index": 0,
    }
    client.query_points.return_value = Mock(points=[point])

    monkeypatch.setattr(
        "vector_store.embed_chunks",
        lambda chunks, model: [[0.1, 0.2, 0.3]],
    )

    results = search_chunks(
        client,
        "treatment",
        model=Mock(),
        top_k=3,
        document_id=HASH,
    )

    assert len(results) == 1
    assert results[0]["document_id"] == HASH
    assert results[0]["text"] == "patient treatment"
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["query_filter"].must[0].match.value == HASH


def test_list_documents_aggregates_chunk_counts():
    client = Mock()
    first = Mock(
        payload={
            "document_id": HASH,
            "filename": "research.txt",
        }
    )
    second = Mock(
        payload={
            "document_id": HASH,
            "filename": "research.txt",
        }
    )
    client.scroll.return_value = ([first, second], None)

    documents = list_documents(client)

    assert documents == [
        {
            "document_id": HASH,
            "filename": "research.txt",
            "chunk_count": 2,
        }
    ]
