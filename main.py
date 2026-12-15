import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, field_validator
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from starlette.concurrency import run_in_threadpool

from config import get_settings
from ingestion import ingest_document
from vector_store import (
    create_vector_store,
    delete_document,
    get_document,
    list_documents,
    search_chunks,
)

logger = logging.getLogger(__name__)
SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    client = QdrantClient(path=settings.qdrant_path)
    try:
        create_vector_store(client, collection_name=settings.collection_name)
        logger.info("Loading embedding model %s", settings.embedding_model)
        model = SentenceTransformer(settings.embedding_model)

        app.state.settings = settings
        app.state.qdrant = client
        app.state.model = model
        yield
    finally:
        client.close()


app = FastAPI(
    title="Life Sciences Document Intelligence API",
    description=(
        "Upload PDF/TXT life-sciences documents, index them with "
        "BGE embeddings in Qdrant, and run semantic search."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    document_id: str | None = Field(
        default=None,
        description="Optional SHA-256 document ID to restrict search scope",
    )

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("document_id must be a 64-character SHA-256 hex digest")
        return value.lower()


class SearchResponse(BaseModel):
    query: str
    document_id: str | None = None
    results: list[dict]


class HealthResponse(BaseModel):
    status: str
    model: str
    collection: str
    qdrant_path: str


@app.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> dict:
    settings = request.app.state.settings
    return {
        "status": "ok",
        "model": settings.embedding_model,
        "collection": settings.collection_name,
        "qdrant_path": settings.qdrant_path,
    }


@app.post("/upload")
async def file_upload(request: Request, file: UploadFile = File(...)) -> dict:
    settings = request.app.state.settings
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension not in {".txt", ".pdf"}:
        raise HTTPException(status_code=400, detail="Unsupported file format")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File exceeds maximum upload size of {settings.max_upload_bytes} bytes"
            ),
        )

    try:
        result = await run_in_threadpool(
            ingest_document,
            content,
            filename,
            request.app.state.qdrant,
            request.app.state.model,
            settings.chunk_size,
            settings.chunk_overlap,
            settings.collection_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Indexing failed for %s", filename)
        raise HTTPException(
            status_code=500,
            detail="Failed to index document",
        ) from exc

    return result


@app.post("/search", response_model=SearchResponse)
async def search_documents(request: Request, search: SearchRequest) -> dict:
    settings = request.app.state.settings

    if search.document_id is not None:
        document = await run_in_threadpool(
            get_document,
            request.app.state.qdrant,
            search.document_id,
            settings.collection_name,
        )
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")

    results = await run_in_threadpool(
        search_chunks,
        request.app.state.qdrant,
        search.query,
        request.app.state.model,
        search.top_k,
        search.document_id,
        settings.collection_name,
    )
    return {
        "query": search.query,
        "document_id": search.document_id,
        "results": results,
    }


@app.get("/documents")
async def get_documents(request: Request) -> list[dict]:
    settings = request.app.state.settings
    return await run_in_threadpool(
        list_documents,
        request.app.state.qdrant,
        settings.collection_name,
    )


@app.get("/documents/{document_id}")
async def get_document_by_id(request: Request, document_id: str) -> dict:
    if not SHA256_PATTERN.fullmatch(document_id):
        raise HTTPException(
            status_code=400,
            detail="document_id must be a 64-character SHA-256 hex digest",
        )

    settings = request.app.state.settings
    document = await run_in_threadpool(
        get_document,
        request.app.state.qdrant,
        document_id.lower(),
        settings.collection_name,
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@app.delete("/documents/{document_id}")
async def remove_document(request: Request, document_id: str) -> dict:
    if not SHA256_PATTERN.fullmatch(document_id):
        raise HTTPException(
            status_code=400,
            detail="document_id must be a 64-character SHA-256 hex digest",
        )

    settings = request.app.state.settings
    deleted = await run_in_threadpool(
        delete_document,
        request.app.state.qdrant,
        document_id.lower(),
        settings.collection_name,
    )
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return {
        "document_id": document_id.lower(),
        "chunks_deleted": deleted,
        "status": "deleted",
    }
