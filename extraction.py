import pymupdf


def extract_txt_pages(content: bytes) -> list[dict]:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Text file must use UTF-8 encoding") from exc
    return [{"page": 1, "text": text}]


def extract_pdf_pages(content: bytes) -> list[dict]:
    pages: list[dict] = []
    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                pages.append({"page": page_number, "text": page.get_text()})
    except pymupdf.FileDataError as exc:
        raise ValueError("PDF file not readable") from exc
    return pages


def extract_pages(content: bytes, extension: str) -> list[dict]:
    if extension == ".txt":
        return extract_txt_pages(content)
    if extension == ".pdf":
        return extract_pdf_pages(content)
    raise ValueError("Unsupported file format")
