from pathlib import Path
from qdrant_client import QdrantClient
from extraction import extract_pages
from chunking import chunk_pages
from embeddings import embed_chunks
from vector_store import store_chunks
from vector_store import create_vector_store, document_exists
from sentence_transformers import SentenceTransformer
from document_identity import calculate_document_id

def ingest_document(
    content: bytes,
    filename: str,
    client,
    model,
    chunk_size: int = 500,
    overlap: int = 100
) -> dict:

    document_id = calculate_document_id(content)
    if document_exists(client, document_id):
        return {
            "document_id": document_id,
            "filename": filename,
            "status": "already_exists",
            "pages": None,
            "chunks_stored": 0
        }
    extension = Path(filename).suffix.lower()
    extracted_pages = extract_pages(content, extension)  # {"pages" : 1, "text": loren ipsum...}
    chunked_pages = chunk_pages(extracted_pages, chunk_size, overlap)    # {page, chunk_index, text}
    if not chunked_pages:
        return {
            "document_id": document_id,
            "filename": filename,
            "status": "empty",
            "pages": len(extracted_pages),
            "chunks_stored": 0
        }

    text = [x["text"] for x in chunked_pages]
    embeds = embed_chunks(text, model)
    store_chunks(document_id,chunked_pages, client, embeds, filename)

    return {
        "document_id": document_id,
        "filename": filename,
        "status": "indexed",
        "pages": len(extracted_pages),
        "chunks_stored": len(chunked_pages)
    }


def main():

    content = Path("sample.txt").read_bytes()

    client = QdrantClient(path="./qdrant_data")

    try:
        create_vector_store(client)

        model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        print(ingest_document(content, "sample.txt", client, model))


    finally:

        client.close()

if __name__ == "__main__":
    main()
