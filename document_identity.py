import hashlib


def calculate_document_id(content: bytes) -> str:
    """Return a stable SHA-256 hex digest for raw document bytes."""
    return hashlib.sha256(content).hexdigest()
