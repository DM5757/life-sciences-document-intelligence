import pytest

from extraction import extract_pages


def test_extract_txt_pages():
    pages = extract_pages(b"Hello research world", ".txt")
    assert pages == [{"page": 1, "text": "Hello research world"}]


def test_extract_txt_rejects_non_utf8():
    with pytest.raises(ValueError, match="UTF-8"):
        extract_pages(b"\xff\xfe", ".txt")


def test_extract_pdf_rejects_invalid_bytes():
    with pytest.raises(ValueError, match="PDF"):
        extract_pages(b"not-a-pdf", ".pdf")


def test_extract_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported"):
        extract_pages(b"data", ".docx")
