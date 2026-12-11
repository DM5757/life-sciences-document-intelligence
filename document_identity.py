import hashlib

def calculate_document_id(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()