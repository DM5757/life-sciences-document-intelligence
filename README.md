# Life Sciences Document Intelligence API

A Python-based document intelligence API for extracting, indexing, and semantically searching medical and life-sciences documents.

Built with **FastAPI**, **Sentence Transformers**, **BGE-small embeddings**, and **Qdrant**.

## Overview

This project enables users to upload PDF or TXT documents, automatically process their contents, and retrieve relevant passages using natural-language queries.

Unlike keyword-based search, semantic retrieval compares vector representations of text to identify conceptually related information.

The current MVP focuses on document ingestion and retrieval. LLM-generated answers and full RAG capabilities are planned as future extensions.

## Features

- PDF and TXT document ingestion
- Text extraction with PyMuPDF
- Page-aware document chunking
- Fixed-character, sentence-aware, and token-aware chunking implementations
- Semantic embeddings using `BAAI/bge-small-en-v1.5`
- Persistent vector storage using local Qdrant
- Cosine-similarity retrieval
- Source metadata including filename, page number, and chunk index
- REST API with automatic Swagger documentation

## Tech Stack

| Component | Technology |
|---|---|
| API | FastAPI, Pydantic |
| Language | Python |
| PDF extraction | PyMuPDF |
| Embeddings | Sentence Transformers, BGE-small |
| Vector database | Qdrant |
| Similarity metric | Cosine similarity |
| API documentation | Swagger UI |

## Architecture

**Document ingestion**

`PDF/TXT → Text Extraction → Chunking → Embeddings → Qdrant`

**Semantic retrieval**

`User Query → Query Embedding → Qdrant Vector Search → Ranked Passages`

The embedding model produces 384-dimensional vectors. Document embeddings are generated during ingestion and stored in Qdrant for subsequent retrieval.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/DM5757/life-sciences-document-intelligence.git
cd life-sciences-document-intelligence
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The embedding model will be downloaded automatically when first initialized.

### 4. Start the API

```bash
uvicorn main:app --port 8000
```

Open the interactive API documentation:

`http://127.0.0.1:8000/docs`

## API Endpoints

### POST /upload

Uploads and indexes a PDF or TXT document.

Example response:

```json
{
  "filename": "research.pdf",
  "pages": 20,
  "chunks_stored": 52
}
```

### POST /search

Performs semantic similarity search over previously indexed documents.

Example request:

```json
{
  "query": "Can a participant withdraw from medical research?",
  "top_k": 3
}
```

Search results include the original passage, similarity score, filename, page number, and chunk index.

### GET /health

Basic application health endpoint.

The project also retains experimental in-memory document CRUD endpoints, which are separate from the persistent Qdrant document index.

## MVP Validation

The ingestion and retrieval pipeline was tested using a 20-page medical research information brochure.

The PDF was successfully processed into 52 chunks. Semantic queries retrieved relevant passages covering informed consent, research methodology, and medication development, with page-level metadata.

These are functional validation results, not a formal measurement of Recall@k, MRR, or retrieval accuracy.

## Current Limitations

- No LLM-generated answers
- No OCR for scanned, image-only PDF pages
- Repeated uploads may create duplicate indexed chunks
- No document-level search filtering
- Fixed-character chunking is used by the ingestion pipeline
- Authentication, upload-size limits, and production deployment are not yet implemented
- The in-memory document CRUD endpoints are separate from Qdrant storage

## Roadmap

- Improve document identification and deduplication
- Compare chunking strategies using retrieval evaluation metrics
- Add document-specific filtering
- Implement retrieval-augmented answer generation
- Add source-grounded answers and citations
- Introduce automated tests and deployment configuration

## Project Status

**Version:** MVP v0.1.0 (local semantic retrieval)

Developed as a hands-on AI engineering project with a focus on understanding the underlying implementation of document processing, embeddings, vector databases, and semantic search.