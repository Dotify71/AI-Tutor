"""Multi-format document extraction, normalization, and chunking with edge-case handling."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
import fitz  # pymupdf
from docx import Document as DocxDocument

from ..connectors.gdrive import DriveFile


@dataclass
class ProcessedChunk:
    doc_id: str
    file_name: str
    source: str
    chunk_index: int
    text: str


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(drive_file: DriveFile) -> tuple[str, str | None]:
    """Extract text from PDF, DOCX, or TXT. Returns (text, warning_reason)."""
    name = drive_file.file_name.lower()
    data = drive_file.content

    if not data:
        return "", "empty file"

    if name.endswith(".pdf"):
        try:
            doc = fitz.open(stream=data, filetype="pdf")
            if doc.is_encrypted:
                return "", "password-locked PDF"
            pages = [page.get_text("text") for page in doc]
            text = clean_text("\n".join(pages))
            if not text:
                return "", "scanned or image-only PDF (no extractable text)"
            return text, None
        except Exception as exc:
            return "", f"corrupt or unreadable PDF: {exc}"

    if name.endswith(".docx"):
        try:
            doc = DocxDocument(io.BytesIO(data))
            parts = [p.text for p in doc.paragraphs if p.text.strip()]
            text = clean_text("\n".join(parts))
            return (text, None) if text else ("", "empty DOCX")
        except Exception as exc:
            return "", f"corrupt or unreadable DOCX: {exc}"

    if name.endswith(".txt") or drive_file.mime_type == "application/vnd.google-apps.document":
        for encoding in ("utf-8", "latin-1", "cp1252"):
            try:
                text = clean_text(data.decode(encoding))
                return (text, None) if text else ("", "empty text file")
            except UnicodeDecodeError:
                continue
        return "", "undecodable text file"

    return "", f"unsupported file type: {drive_file.file_name}"


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into overlapping word-aware chunks."""
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            space = text.rfind(" ", start, end)
            if space > start + chunk_size // 2:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def process_drive_file(drive_file: DriveFile) -> tuple[list[ProcessedChunk], str | None]:
    """Extract, clean, chunk, and attach metadata to a DriveFile."""
    text, warning = extract_text(drive_file)
    if not text:
        return [], warning
    pieces = chunk_text(text)
    chunks = [
        ProcessedChunk(
            doc_id=drive_file.doc_id,
            file_name=drive_file.file_name,
            source=drive_file.source,
            chunk_index=i,
            text=piece,
        )
        for i, piece in enumerate(pieces)
    ]
    return chunks, None
