"""Document validation, text extraction, cleaning, and overlapping chunking.

Supports PDF (via pypdf) and plain text (TXT) documents while preserving
document names and page numbers as chunk metadata.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from pypdf import PdfReader
from pypdf.errors import PdfReadError

ALLOWED_EXTENSIONS = (".pdf", ".txt")


class DocumentProcessingError(Exception):
    """Raised when an uploaded document fails validation or text extraction."""


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a single text chunk extracted from a document with metadata."""

    text: str
    document_name: str
    page_number: Optional[int]
    chunk_index: int
    file_type: str
    doc_hash: str

    def to_metadata(self, session_id: str) -> dict[str, str | int | bool]:
        """Convert chunk metadata into ChromaDB-compatible primitive types."""
        return {
            "session_id": session_id,
            "document_name": self.document_name,
            "page_number": self.page_number if self.page_number is not None else 0,
            "has_page": self.page_number is not None,
            "chunk_index": self.chunk_index,
            "file_type": self.file_type,
            "doc_hash": self.doc_hash,
        }


@dataclass(frozen=True)
class ProcessedDocument:
    """Summary and extracted chunks for a successfully processed document."""

    document_name: str
    file_type: str
    doc_hash: str
    page_count: int
    char_count: int
    chunks: list[DocumentChunk]


def compute_file_hash(file_bytes: bytes) -> str:
    """Return the SHA-256 hex digest of raw document bytes for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def clean_text(raw_text: str) -> str:
    """Normalize Unicode, fix PDF artifacts, and clean whitespace."""
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = "".join(
        ch for ch in text if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )

    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_text_recursive(text: str, max_length: int, separators: list[str]) -> list[str]:
    """Split text recursively using ordered semantic separators."""
    if len(text) <= max_length:
        return [text] if text else []

    if not separators:
        return [text[i : i + max_length] for i in range(0, len(text), max_length)]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + max_length] for i in range(0, len(text), max_length)]

    parts = text.split(sep)
    if len(parts) == 1:
        return _split_text_recursive(text, max_length, remaining_seps)

    segments: list[str] = []
    current = ""
    for idx, part in enumerate(parts):
        piece = part if idx == len(parts) - 1 else part + sep
        if len(piece) > max_length:
            if current.strip():
                segments.append(current.strip())
                current = ""
            segments.extend(_split_text_recursive(piece.strip(), max_length, remaining_seps))
        elif len(current) + len(piece) <= max_length:
            current += piece
        else:
            if current.strip():
                segments.append(current.strip())
            current = piece

    if current.strip():
        segments.append(current.strip())

    return segments


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split cleaned text into overlapping, semantically coherent chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]
    base_segments = _split_text_recursive(cleaned, chunk_size, separators)

    if chunk_overlap == 0 or len(base_segments) <= 1:
        return base_segments

    chunks: list[str] = []
    for idx, segment in enumerate(base_segments):
        if idx == 0:
            chunks.append(segment)
            continue

        prev_chunk = chunks[-1]
        overlap_candidate = prev_chunk[-chunk_overlap:]
        first_space = overlap_candidate.find(" ")
        if 0 <= first_space < len(overlap_candidate) - 1:
            overlap_prefix = overlap_candidate[first_space + 1 :].strip()
        else:
            overlap_prefix = overlap_candidate.strip()

        if overlap_prefix and not segment.startswith(overlap_prefix):
            combined = f"{overlap_prefix} {segment}".strip()
            if len(combined) > chunk_size + chunk_overlap:
                combined = segment
        else:
            combined = segment

        chunks.append(combined)

    return [c for c in chunks if c.strip()]


class DocumentProcessor:
    """Validates, extracts, cleans, and chunks PDF and TXT documents."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        max_file_size_bytes: int = 20 * 1024 * 1024,
        allowed_extensions: tuple[str, ...] = ALLOWED_EXTENSIONS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_file_size_bytes = max_file_size_bytes
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)

    def validate_file(self, filename: str, file_bytes: bytes) -> str:
        """Validate filename extension and payload size, returning normalized extension."""
        if not filename or not filename.strip():
            raise DocumentProcessingError("Uploaded file is missing a valid filename.")

        ext = Path(filename).suffix.lower()
        if ext not in self.allowed_extensions:
            supported = ", ".join(self.allowed_extensions)
            raise DocumentProcessingError(
                f"Unsupported file type for '{filename}'. Allowed types: {supported}."
            )

        if not file_bytes or len(file_bytes) == 0:
            raise DocumentProcessingError(f"'{filename}' is empty (0 bytes).")

        if len(file_bytes) > self.max_file_size_bytes:
            max_mb = self.max_file_size_bytes / (1024 * 1024)
            actual_mb = len(file_bytes) / (1024 * 1024)
            raise DocumentProcessingError(
                f"'{filename}' ({actual_mb:.1f} MB) exceeds the {max_mb:.0f} MB size limit."
            )

        return ext

    def _extract_txt_pages(
        self, filename: str, file_bytes: bytes
    ) -> tuple[int, list[tuple[Optional[int], str]]]:
        """Decode plain text bytes using safe encoding fallbacks."""
        if b"\x00" in file_bytes[:4096]:
            raise DocumentProcessingError(
                f"'{filename}' appears to contain binary data and cannot be read as plain text."
            )

        decoded: Optional[str] = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded = file_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if decoded is None:
            raise DocumentProcessingError(
                f"'{filename}' could not be decoded as valid text."
            )

        cleaned = clean_text(decoded)
        if not cleaned:
            raise DocumentProcessingError(
                f"'{filename}' contains no readable text content."
            )

        return 1, [(None, cleaned)]

    def _extract_pdf_pages(
        self, filename: str, file_bytes: bytes
    ) -> tuple[int, list[tuple[Optional[int], str]]]:
        """Extract and clean per-page text from a PDF byte stream."""
        if not file_bytes.lstrip().startswith(b"%PDF"):
            raise DocumentProcessingError(
                f"'{filename}' does not appear to be a valid PDF file."
            )

        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            if reader.is_encrypted:
                try:
                    decrypt_result = reader.decrypt("")
                except Exception as exc:
                    raise DocumentProcessingError(
                        f"'{filename}' is encrypted and cannot be processed."
                    ) from exc
                if not decrypt_result:
                    raise DocumentProcessingError(
                        f"'{filename}' is password-protected and cannot be processed."
                    )

            total_pages = len(reader.pages)
            if total_pages == 0:
                raise DocumentProcessingError(f"'{filename}' has zero pages.")

            pages: list[tuple[Optional[int], str]] = []
            for page_num, page in enumerate(reader.pages, start=1):
                raw_page_text = page.extract_text() or ""
                cleaned_page = clean_text(raw_page_text)
                if cleaned_page:
                    pages.append((page_num, cleaned_page))

        except DocumentProcessingError:
            raise
        except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
            raise DocumentProcessingError(
                f"'{filename}' is corrupted or unreadable as a PDF ({exc})."
            ) from exc

        if not pages:
            raise DocumentProcessingError(
                f"'{filename}' contains no extractable text (it may be empty or a scanned image PDF)."
            )

        return total_pages, pages

    def process_file(self, filename: str, file_bytes: bytes) -> ProcessedDocument:
        """Validate, extract, clean, and chunk a single PDF or TXT file."""
        ext = self.validate_file(filename, file_bytes)
        safe_name = Path(filename).name
        doc_hash = compute_file_hash(file_bytes)

        if ext == ".pdf":
            page_count, page_entries = self._extract_pdf_pages(safe_name, file_bytes)
            file_type = "pdf"
        else:
            page_count, page_entries = self._extract_txt_pages(safe_name, file_bytes)
            file_type = "txt"

        chunks: list[DocumentChunk] = []
        total_chars = 0
        chunk_counter = 0

        for page_num, page_text in page_entries:
            total_chars += len(page_text)
            page_chunks = chunk_text(
                page_text,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for piece in page_chunks:
                chunks.append(
                    DocumentChunk(
                        text=piece,
                        document_name=safe_name,
                        page_number=page_num,
                        chunk_index=chunk_counter,
                        file_type=file_type,
                        doc_hash=doc_hash,
                    )
                )
                chunk_counter += 1

        if not chunks:
            raise DocumentProcessingError(
                f"'{safe_name}' yielded zero usable text chunks after processing."
            )

        return ProcessedDocument(
            document_name=safe_name,
            file_type=file_type,
            doc_hash=doc_hash,
            page_count=page_count,
            char_count=total_chars,
            chunks=chunks,
        )

    def process_files(
        self, files: Iterable[tuple[str, bytes]]
    ) -> tuple[list[ProcessedDocument], list[tuple[str, str]]]:
        """Process a batch of (filename, bytes) tuples without failing the whole batch."""
        processed: list[ProcessedDocument] = []
        errors: list[tuple[str, str]] = []

        for filename, file_bytes in files:
            try:
                processed.append(self.process_file(filename, file_bytes))
            except DocumentProcessingError as exc:
                errors.append((filename or "unknown", str(exc)))

        return processed, errors
