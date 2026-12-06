import pymupdf

def extract_txt_pages(content: bytes) -> list[dict]:
    pages = []
    try:
        text = content.decode("UTF-8")
        pages.append({"page": 1, "text": text})
    except UnicodeDecodeError:
        raise ValueError("Text file must use UTF-8 encoding")
    return pages

def extract_pdf_pages(content: bytes) -> list[dict]:
    pages = []
    try:
        with pymupdf.open(stream = content, filetype ="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text()
                pages.append({"page": page_number, "text": text})
    except pymupdf.FileDataError:
         raise ValueError("PDF file not readable")
    return pages

def extract_pages(content: bytes, extension: str) -> list[dict]:
    if extension == ".txt":
        return extract_txt_pages(content)

    if extension == ".pdf":
        return extract_pdf_pages(content)

    raise ValueError("Unsupported file format")
