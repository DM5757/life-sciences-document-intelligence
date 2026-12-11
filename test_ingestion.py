from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from ingestion import ingest_document
from vector_store import create_vector_store, document_exists
from document_identity import calculate_document_id


def test_duplicate_ingestion(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))

    try:
        create_vector_store(client)

        model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        # Your test implementation goes here
        content = (
            b"The patient received treatment. "
            b"The clinical trial lasted six weeks."
        )

        filename = "research.txt"

        first_result = ingest_document(content, filename, client, model)

        count_after_first = client.count(
            collection_name="medical_documents",
            exact=True
        ).count

        second_result = ingest_document(content, filename, client, model)

        count_after_second = client.count(
            collection_name="medical_documents",
            exact=True
        ).count

        document_id = calculate_document_id(content)

        first = ingest_document(
            content, "research.txt", client, model
        )

        second = ingest_document(
            content, "renamed_research.txt", client, model
        )

        assert second["status"] == "already_exists"

        assert document_exists(client, document_id) is True

        assert first_result["status"] == "indexed"
        assert first_result["chunks_stored"] > 0

        assert second_result["status"] == "already_exists"
        assert second_result["chunks_stored"] == 0

        assert first_result["document_id"] == second_result["document_id"]

        assert count_after_first > 0
        assert count_after_first == count_after_second

        assert count_after_first == first_result["chunks_stored"]

    finally:
        client.close()
