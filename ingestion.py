from pathlib import Path
from typing import Any

from chunking import chunk_pages
from config import get_settings
from document_identity import calculate_document_id
from embeddings import embed_chunks
from extraction import extract_pages
from vector_store import document_exists, store_chunks


def ingest_document(
    content: bytes,
    filename: str,
    client: Any,
    model: Any,
    chunk_size: int | None = None,
    overlap: int | None = None,
    collection_name: str | None = None,
) -> dict:
    settings = get_settings()
    resolved_chunk_size = chunk_size if chunk_size is not None else settings.chunk_size
    resolved_overlap = overlap if overlap is not None else settings.chunk_overlap

    document_id = calculate_document_id(content)
    if document_exists(client, document_id, collection_name=collection_name):
        return {
            "document_id": document_id,
            "filename": filename,
            "status": "already_exists",
            "pages": None,
            "chunks_stored": 0,
        }

    extension = Path(filename).suffix.lower()
    extracted_pages = extract_pages(content, extension)
    chunked_pages = chunk_pages(extracted_pages, resolved_chunk_size, resolved_overlap)

    if not chunked_pages:
        return {
            "document_id": document_id,
            "filename": filename,
            "status": "empty",
            "pages": len(extracted_pages),
            "chunks_stored": 0,
        }

    texts = [chunk["text"] for chunk in chunked_pages]
    embeds = embed_chunks(texts, model)
    store_chunks(
        document_id,
        chunked_pages,
        client,
        embeds,
        filename,
        collection_name=collection_name,
    )

    return {
        "document_id": document_id,
        "filename": filename,
        "status": "indexed",
        "pages": len(extracted_pages),
        "chunks_stored": len(chunked_pages),
    }
