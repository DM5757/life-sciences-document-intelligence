from pydantic import BaseModel, Field
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from starlette.concurrency import run_in_threadpool
from vector_store import create_vector_store, search_chunks
from ingestion import ingest_document


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = QdrantClient(path="./qdrant_data")

    try:
        create_vector_store(client)
        model = SentenceTransformer("BAAI/bge-small-en-v1.5")

        app.state.qdrant = client
        app.state.model = model

        yield

    finally:
        client.close()

app = FastAPI(lifespan=lifespan)
documents = {}
doc_id = 0


@app.get("/health")
def get_health():
    return {"status" : "ok"}

@app.get("/documents/{document_id}")
def get_docs(document_id: int):
    if document_id in documents:
        return documents[document_id]
    else:
        raise HTTPException(
            status_code = 404,
            detail = "Document not found"
        )

@app.get("/documents")
def get_documents():
    return [
        {"id": document_id, "document": doc}
        for document_id, doc in documents.items()
    ]

class Document(BaseModel):
    title : str
    category: str
    pages : int = Field(gt=0)

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)

@app.post("/search")
async def search_documents(request: Request, search: SearchRequest):

    result_chunks = await run_in_threadpool(search_chunks, request.app.state.qdrant, search.query, request.app.state.model, search.top_k)

    return {
        "query" : search.query,
        "results" : result_chunks
    }


@app.post("/documents")
def post_docs(doc:Document):
    global doc_id
    doc_id +=1
    documents[doc_id] = doc
    return {"id": doc_id, "document": doc}

@app.post("/upload")
async def file_upload(request : Request, file: UploadFile = File(...)):
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension!=".txt" and extension!=".pdf":
        raise HTTPException(
            status_code = 400,
            detail = "Unsupported file format"
        )

    content = await file.read()
    try:

        result = await run_in_threadpool(
            ingest_document,
            content,
            filename,
            request.app.state.qdrant,
            request.app.state.model
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return result


@app.put("/documents/{document_id}")
def put_docs(document_id: int, doc: Document):
    if document_id in documents:
        documents[document_id] = doc
        return {"id": document_id, "document": doc}
    else:
        raise HTTPException(
            status_code = 404,
            detail = "Document not found"
        )

@app.delete("/documents/{document_id}")
def del_doc(document_id: int):
    if document_id in documents:
        return documents.pop(document_id)
    else:
        raise HTTPException(
            status_code = 404,
            detail = "Document not found"
        )
