import re
from transformers import AutoTokenizer
# Split text into chunks using Python slicing.
# Implement character overlap.
# Return the chunks as a list of strings.
# Raise ValueError if chunk_size <= 0.
# Raise ValueError if overlap < 0 or overlap >= chunk_size.
# Return an empty list for empty input text.



def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []

    if chunk_size <= 0 :
        raise ValueError("Chunk size must be positive")

    if overlap < 0 :
        raise  ValueError("Overlap can not be negative")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    for i in range(0,len(text), chunk_size - overlap):
        chunks.append(text[i:i+chunk_size])

        if i + chunk_size >= len(text):
            break

    return chunks

def chunk_pages( pages : list[dict], chunk_size: int, overlap: int) -> list[dict]:
    chunk_doc = []
    chunk_index = 0
    for page in pages:
        page_chunks = chunk_text(page["text"], chunk_size, overlap)

        for chunk in page_chunks:
            chunk_doc.append({"page" : page["page"], "chunk_index" : chunk_index, "text" : chunk})
            chunk_index+=1

    return chunk_doc

def sentence_chunk_text( text: str, chunk_size: int) -> list[str]:

    if chunk_size <=0:
        raise ValueError("Chunk size must be positive")

    if not text.strip():
        return []

    pattern = r"(?<=[\.\?\!])\s+"
    sentences = re.split(pattern, text) # list of sentences
    chunk_sentence = [] # list of chunks (sized sentences)
    current_chunk = [] # current chunk (with resp to size)

    for sentence in sentences:
        candidate = " ".join(current_chunk + [sentence])

        if len(candidate) <= chunk_size:
            current_chunk.append(sentence)

        elif len(sentence) > chunk_size:
            if current_chunk:
                chunk_sentence.append(" ".join(current_chunk))
            chunk_sentence.append(sentence)
            current_chunk.clear()

        else: # candidate is bigger than chunk size
            chunk_sentence.append(" ".join(current_chunk))
            current_chunk.clear()
            current_chunk.append(sentence)

    if current_chunk:
        chunk_sentence.append(" ".join(current_chunk))

    return chunk_sentence

def token_chunk_text(text :str, chunk_size: int, overlap: int, tokenizer) -> list[str]:
    token_chunks = []
    if chunk_size <= 0 :
        raise ValueError("Chunk size must be positive")

    if overlap < 0 :
        raise  ValueError("Overlap can not be negative")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    if not text:
        return token_chunks

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    for i in range(0, len(token_ids), chunk_size-overlap):

        token_slice = token_ids[i:i + chunk_size]

        decoded_chunk = tokenizer.decode(
            token_slice,
            skip_special_tokens=True
        )

        token_chunks.append(decoded_chunk)

        if i+chunk_size >= len(token_ids):
            break

    return token_chunks
