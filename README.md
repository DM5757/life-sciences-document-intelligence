# Life Sciences Document Intelligence API

A FastAPI service that ingests PDF and TXT life-sciences documents, embeds them with `BAAI/bge-small-en-v1.5`, stores vectors in local Qdrant, and exposes semantic search with optional document-level filtering and SHA-256 deduplication.

Independently developed as a practical document-intelligence backend focused on ingestion quality, retrieval APIs, and local deployability.

## Practical use case

Researchers and engineers can upload clinical or medical research files and query them in natural language. The API returns ranked passages with filename, page, chunk index, and document ID metadata suitable for downstream RAG or review workflows.

## Features

- PDF and TXT upload with UTF-8 validation and malformed-PDF handling
- Page-aware fixed-character chunking
- Normalized SentenceTransformers embeddings (`BAAI/bge-small-en-v1.5`, 384-d)
- Persistent local Qdrant vector storage
- Global semantic search and SHA-256 document-filtered search
- SHA-256 document identity with duplicate-ingestion prevention
- Document listing, retrieval, and deletion by document ID
- Configurable upload-size limits and chunking via environment variables
- Health endpoint with model and collection metadata
- Unit tests, Qdrant integration tests, Ruff linting, and GitHub Actions CI
- Docker and Docker Compose packaging

## Technology stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic, Uvicorn |
| Extraction | PyMuPDF |
| Embeddings | Sentence Transformers, BGE-small |
| Vector store | Qdrant (embedded local path) |
| Quality | Pytest, Ruff, GitHub Actions |
| Packaging | Docker, Docker Compose |

## Architecture

```mermaid
flowchart LR
    A[PDF / TXT upload] --> B[Extract pages]
    B --> C[Chunk text]
    C --> D[Embed with BGE-small]
    D --> E[Qdrant upsert]
    F[Search query] --> G[Embed query]
    G --> H[Qdrant similarity search]
    H --> I[Ranked passages + metadata]
    E --> H
```

Ingestion and embedding run in a thread pool so FastAPI’s event loop stays responsive.

## Project layout

| Path | Role |
|---|---|
| `main.py` | FastAPI routes and lifespan wiring |
| `ingestion.py` | Extract → chunk → embed → store pipeline |
| `vector_store.py` | Qdrant collection, search, list, delete |
| `extraction.py` | PDF/TXT page extraction |
| `chunking.py` | Chunking helpers |
| `embeddings.py` | Embedding wrapper |
| `document_identity.py` | SHA-256 document IDs |
| `config.py` | Environment-backed settings |

## Installation

```bash
git clone https://github.com/DM5757/life-sciences-document-intelligence.git
cd life-sciences-document-intelligence
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

The embedding model downloads automatically on first startup (or during the Docker image build).

## Local development

```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

- API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

No separate Qdrant server is required. Embedded Qdrant stores data under `QDRANT_PATH` (default `./qdrant_data`).

## Docker

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Persistent volumes keep Qdrant data and the Hugging Face model cache between restarts.

## API reference

### `GET /health`

Returns service status and runtime configuration.

```json
{
  "status": "ok",
  "model": "BAAI/bge-small-en-v1.5",
  "collection": "medical_documents",
  "qdrant_path": "./qdrant_data"
}
```

### `POST /upload`

Multipart form field: `file` (`.pdf` or `.txt`).

Example indexed response:

```json
{
  "document_id": "a3f1...64-char-sha256...",
  "filename": "research.pdf",
  "status": "indexed",
  "pages": 20,
  "chunks_stored": 52
}
```

Duplicate upload of identical bytes:

```json
{
  "document_id": "a3f1...",
  "filename": "research.pdf",
  "status": "already_exists",
  "pages": null,
  "chunks_stored": 0
}
```

### `POST /search`

```json
{
  "query": "Can a participant withdraw from medical research?",
  "top_k": 3,
  "document_id": null
}
```

`document_id` is optional. When provided, it must be a 64-character SHA-256 hex digest and the document must already exist.

### `GET /documents`

Lists indexed documents with `document_id`, `filename`, and `chunk_count`.

### `GET /documents/{document_id}`

Returns metadata for one document.

### `DELETE /documents/{document_id}`

Deletes all chunks for that document ID.

## Example requests (PowerShell)

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/upload `
  -Form @{ file = Get-Item .\research.pdf }

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/search `
  -ContentType "application/json" `
  -Body '{"query":"informed consent","top_k":3}'
```

## Testing

```powershell
ruff check .
ruff format --check .
pytest
```

Integration tests create isolated temporary Qdrant directories and load the real embedding model. First runs may download model weights.

## Configuration

Copy `.env.example` to `.env`. Important variables:

| Variable | Default | Purpose |
|---|---|---|
| `QDRANT_PATH` | `./qdrant_data` | Local vector storage directory |
| `COLLECTION_NAME` | `medical_documents` | Qdrant collection |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | SentenceTransformers model |
| `EMBEDDING_DIM` | `384` | Vector size |
| `MAX_UPLOAD_BYTES` | `10485760` | Upload size limit (10 MB) |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `100` | Character overlap |

## Deployment considerations

- Prefer a machine with enough disk for model cache and Qdrant storage.
- Mount `qdrant_data` and Hugging Face cache as persistent volumes.
- Place a reverse proxy (nginx/Caddy) in front for TLS if exposing beyond localhost.
- This API does not include authentication; add a gateway or auth layer before public exposure.
- First cold start downloads the embedding model unless baked into the Docker image.

## Known limitations

- No OCR for scanned image-only PDFs
- No LLM answer generation (retrieval only)
- Document listing scans collection payloads (fine for local/MVP scale)
- Fixed-character chunking is used by the production ingestion path
- Cosine similarity scores are useful for ranking, not calibrated probabilities

## License

Use and adapt for portfolio and learning purposes unless a separate license file is added.
