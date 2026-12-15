from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from document_identity import calculate_document_id
from ingestion import ingest_document
from vector_store import create_vector_store, document_exists, search_chunks


def test_duplicate_ingestion(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))

    try:
        create_vector_store(client)
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        content = (
            b"The patient received treatment. The clinical trial lasted six weeks."
        )
        filename = "research.txt"
        document_id = calculate_document_id(content)

        first_result = ingest_document(content, filename, client, model)
        count_after_first = client.count(
            collection_name="medical_documents",
            exact=True,
        ).count

        second_result = ingest_document(content, "renamed_research.txt", client, model)
        count_after_second = client.count(
            collection_name="medical_documents",
            exact=True,
        ).count

        assert first_result["status"] == "indexed"
        assert first_result["chunks_stored"] > 0
        assert second_result["status"] == "already_exists"
        assert second_result["chunks_stored"] == 0
        assert (
            first_result["document_id"] == second_result["document_id"] == document_id
        )
        assert document_exists(client, document_id) is True
        assert count_after_first > 0
        assert count_after_first == count_after_second
        assert count_after_first == first_result["chunks_stored"]
    finally:
        client.close()


def test_document_filtered_search(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant_filtered"))

    try:
        create_vector_store(client)
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        first = b"The patient received antibiotic treatment in the clinic."
        second = b"The basketball team won the championship after overtime."

        first_result = ingest_document(first, "medical.txt", client, model)
        second_result = ingest_document(second, "sports.txt", client, model)

        results = search_chunks(
            client,
            "patient antibiotic treatment",
            model,
            top_k=3,
            document_id=first_result["document_id"],
        )

        assert first_result["status"] == "indexed"
        assert second_result["status"] == "indexed"
        assert results
        assert all(
            item["document_id"] == first_result["document_id"] for item in results
        )
    finally:
        client.close()


def test_empty_document_ingestion(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant_empty"))

    try:
        create_vector_store(client)
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        result = ingest_document(b"", "blank.txt", client, model)

        assert result["status"] == "empty"
        assert result["chunks_stored"] == 0
        assert client.count(collection_name="medical_documents", exact=True).count == 0
    finally:
        client.close()
