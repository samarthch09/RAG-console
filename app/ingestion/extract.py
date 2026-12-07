"""Turn an uploaded file into page-numbered text, then into chunks."""
from __future__ import annotations

import io
from dataclasses import dataclass

from app.rag import chunking
from app.rag.types import ChunkSpec

SUPPORTED = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown"}


class ExtractionError(ValueError):
    """The file could not be read as the type its name claims."""


@dataclass
class Page:
    number: int | None   # 1-based for PDFs; None for plain text
    text: str


def file_type(filename: str) -> str:
    """Return the file's extension if supported, else raise ExtractionError."""
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if ext not in SUPPORTED:
        raise ExtractionError(f"Unsupported file type '{ext or filename}'. Upload PDF, TXT or MD.")
    return ext


def extract(filename: str, data: bytes) -> list[Page]:
    ext = file_type(filename)
    if ext == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [Page(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
        except (PdfReadError, ValueError, KeyError) as exc:
            raise ExtractionError(f"Could not read PDF: {exc}") from exc
    else:
        try:
            pages = [Page(None, data.decode("utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise ExtractionError("Text files must be UTF-8.") from exc
    if not any(p.text.strip() for p in pages):
        raise ExtractionError("No extractable text (scanned PDFs need OCR, which is not supported).")
    return pages


def chunk_pages(filename: str, pages: list[Page], size: int = 1000, overlap: int = 150) -> list[ChunkSpec]:
    """Chunk each page on its own so every chunk keeps its page number.
    Markdown is split on headings so chunks keep their section title."""
    out: list[ChunkSpec] = []
    markdown = filename.lower().endswith(".md")
    for page in pages:
        specs = (chunking.section_aware(page.text, max_chars=size) if markdown
                 else chunking.recursive(page.text, size=size, overlap=overlap))
        for s in specs:
            s.chunk_index = len(out)
            s.page_number = page.number
            out.append(s)
    return out
