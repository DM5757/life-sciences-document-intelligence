import re


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    if overlap < 0:
        raise ValueError("Overlap can not be negative")
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")
    if not text:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        chunks.append(text[i : i + chunk_size])
        if i + chunk_size >= len(text):
            break
    return chunks


def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    chunk_doc: list[dict] = []
    chunk_index = 0
    for page in pages:
        page_chunks = chunk_text(page["text"], chunk_size, overlap)
        for chunk in page_chunks:
            if not chunk.strip():
                continue
            chunk_doc.append(
                {
                    "page": page["page"],
                    "chunk_index": chunk_index,
                    "text": chunk,
                }
            )
            chunk_index += 1
    return chunk_doc


def sentence_chunk_text(text: str, chunk_size: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    if not text.strip():
        return []

    sentences = re.split(r"(?<=[.?!])\s+", text)
    chunk_sentence: list[str] = []
    current_chunk: list[str] = []

    for sentence in sentences:
        candidate = " ".join(current_chunk + [sentence])
        if len(candidate) <= chunk_size:
            current_chunk.append(sentence)
        elif len(sentence) > chunk_size:
            if current_chunk:
                chunk_sentence.append(" ".join(current_chunk))
            chunk_sentence.append(sentence)
            current_chunk.clear()
        else:
            chunk_sentence.append(" ".join(current_chunk))
            current_chunk = [sentence]

    if current_chunk:
        chunk_sentence.append(" ".join(current_chunk))
    return chunk_sentence


def token_chunk_text(text: str, chunk_size: int, overlap: int, tokenizer) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    if overlap < 0:
        raise ValueError("Overlap can not be negative")
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")
    if not text:
        return []

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    token_chunks: list[str] = []
    step = chunk_size - overlap
    for i in range(0, len(token_ids), step):
        token_slice = token_ids[i : i + chunk_size]
        token_chunks.append(tokenizer.decode(token_slice, skip_special_tokens=True))
        if i + chunk_size >= len(token_ids):
            break
    return token_chunks
