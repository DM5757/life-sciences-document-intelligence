from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main
from config import get_settings


@pytest.fixture
def api_client(monkeypatch, tmp_path):
    get_settings.cache_clear()
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "api_qdrant"))
    get_settings.cache_clear()

    mock_model = Mock()
    monkeypatch.setattr(
        main,
        "SentenceTransformer",
        lambda *args, **kwargs: mock_model,
    )

    with TestClient(main.app) as client:
        yield client

    get_settings.cache_clear()


def test_health(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert "collection" in body
    assert "qdrant_path" in body


def test_upload_rejects_unsupported_extension(api_client):
    response = api_client.post(
        "/upload",
        files={"file": ("notes.docx", b"hello", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported file format"


def test_upload_rejects_empty_file(api_client):
    response = api_client.post(
        "/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty"


def test_upload_rejects_oversized_file(api_client):
    api_client.app.state.settings.max_upload_bytes = 4
    response = api_client.post(
        "/upload",
        files={"file": ("big.txt", b"12345", "text/plain")},
    )
    assert response.status_code == 413


def test_upload_success(api_client, monkeypatch):
    monkeypatch.setattr(
        main,
        "ingest_document",
        lambda *args, **kwargs: {
            "document_id": "a" * 64,
            "filename": "research.txt",
            "status": "indexed",
            "pages": 1,
            "chunks_stored": 2,
        },
    )

    response = api_client.post(
        "/upload",
        files={"file": ("research.txt", b"patient treatment", "text/plain")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "indexed"
    assert body["chunks_stored"] == 2
    assert len(body["document_id"]) == 64


def test_search_validation_error(api_client):
    response = api_client.post("/search", json={"query": "", "top_k": 3})
    assert response.status_code == 422


def test_search_invalid_document_id(api_client):
    response = api_client.post(
        "/search",
        json={"query": "treatment", "top_k": 3, "document_id": "not-a-hash"},
    )
    assert response.status_code == 422


def test_search_document_not_found(api_client, monkeypatch):
    monkeypatch.setattr(main, "get_document", lambda *args, **kwargs: None)

    response = api_client.post(
        "/search",
        json={"query": "treatment", "top_k": 3, "document_id": "b" * 64},
    )
    assert response.status_code == 404


def test_search_success(api_client, monkeypatch):
    monkeypatch.setattr(
        main,
        "search_chunks",
        lambda *args, **kwargs: [
            {
                "id": "1",
                "document_id": "c" * 64,
                "text": "patient treatment",
                "score": 0.88,
                "filename": "research.txt",
                "page": 1,
                "chunk_index": 0,
            }
        ],
    )

    response = api_client.post("/search", json={"query": "treatment", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "treatment"
    assert body["document_id"] is None
    assert len(body["results"]) == 1
    assert body["results"][0]["document_id"] == "c" * 64


def test_list_documents(api_client, monkeypatch):
    monkeypatch.setattr(
        main,
        "list_documents",
        lambda *args, **kwargs: [
            {
                "document_id": "e" * 64,
                "filename": "research.txt",
                "chunk_count": 3,
            }
        ],
    )
    response = api_client.get("/documents")
    assert response.status_code == 200
    assert response.json()[0]["chunk_count"] == 3


def test_get_and_delete_document(api_client, monkeypatch):
    doc_id = "d" * 64

    monkeypatch.setattr(
        main,
        "get_document",
        lambda *args, **kwargs: {
            "document_id": doc_id,
            "filename": "research.txt",
            "chunk_count": 2,
        },
    )
    monkeypatch.setattr(main, "delete_document", lambda *args, **kwargs: 2)

    get_response = api_client.get(f"/documents/{doc_id}")
    assert get_response.status_code == 200
    assert get_response.json()["chunk_count"] == 2

    delete_response = api_client.delete(f"/documents/{doc_id}")
    assert delete_response.status_code == 200
    assert delete_response.json()["chunks_deleted"] == 2


def test_get_document_invalid_id(api_client):
    response = api_client.get("/documents/not-a-hash")
    assert response.status_code == 400
