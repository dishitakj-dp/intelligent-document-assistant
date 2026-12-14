"""Automated tests for document validation, extraction, cleaning, and chunking."""

from __future__ import annotations

import io
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from document_processor import (
    DocumentProcessingError,
    DocumentProcessor,
    chunk_text,
    clean_text,
)


def _escape_pdf_text(text: str) -> str:
    """Escape parentheses and backslashes for PDF literal string operators."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_bytes(page_texts: list[str], encrypt_password: str | None = None) -> bytes:
    """Create a valid in-memory PDF containing extractable text on each page."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )

    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_dict})}
        )
        page[NameObject("/Resources")] = resources

        if text:
            stream = DecodedStreamObject()
            safe = _escape_pdf_text(text)
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)

    if encrypt_password:
        writer.encrypt(encrypt_password)

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_clean_text_normalizes_whitespace_and_hyphens() -> None:
    raw = "Hello   world!\r\nThis is a hy-\nphenated word.\n\n\n\nNext\t\tparagraph.\x00"
    cleaned = clean_text(raw)
    assert cleaned == "Hello world!\nThis is a hyphenated word.\n\nNext paragraph."


def test_chunk_text_respects_size_and_overlap() -> None:
    sentences = [f"Sentence number {i} provides detailed information about RAG systems." for i in range(1, 25)]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=220, chunk_overlap=45)

    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk) <= 270
        assert len(chunk.strip()) > 0

    first_tail_words = chunks[0].split()[-3:]
    assert any(word in chunks[1] for word in first_tail_words)


def test_extract_txt_preserves_metadata_and_chunks() -> None:
    processor = DocumentProcessor(chunk_size=120, chunk_overlap=25)
    content = (
        "Retrieval-Augmented Generation combines semantic search with LLM synthesis. "
        "It ensures responses are grounded in verified source documents rather than memory."
    ).encode("utf-8")

    doc = processor.process_file("notes.txt", content)

    assert doc.document_name == "notes.txt"
    assert doc.file_type == "txt"
    assert doc.page_count == 1
    assert len(doc.chunks) >= 2
    for idx, chunk in enumerate(doc.chunks):
        assert chunk.document_name == "notes.txt"
        assert chunk.page_number is None
        assert chunk.chunk_index == idx
        meta = chunk.to_metadata(session_id="sess-123")
        assert meta["session_id"] == "sess-123"
        assert meta["has_page"] is False
        assert meta["page_number"] == 0


def test_extract_multipage_pdf_preserves_page_numbers() -> None:
    processor = DocumentProcessor(chunk_size=200, chunk_overlap=30)
    pdf_bytes = _build_pdf_bytes(
        [
            "Quarterly revenue increased by 18 percent in North America.",
            "Engineering headcount expanded to 42 full-time specialists.",
        ]
    )

    doc = processor.process_file("annual_report.pdf", pdf_bytes)

    assert doc.document_name == "annual_report.pdf"
    assert doc.file_type == "pdf"
    assert doc.page_count == 2
    assert len(doc.chunks) == 2
    assert doc.chunks[0].page_number == 1
    assert "Quarterly revenue" in doc.chunks[0].text
    assert doc.chunks[1].page_number == 2
    assert "Engineering headcount" in doc.chunks[1].text
    assert doc.chunks[0].to_metadata("s1")["has_page"] is True


def test_rejects_empty_unsupported_oversized_and_corrupted_files() -> None:
    processor = DocumentProcessor(max_file_size_bytes=1024)

    with pytest.raises(DocumentProcessingError, match="empty"):
        processor.process_file("empty.txt", b"")

    with pytest.raises(DocumentProcessingError, match="Unsupported file type"):
        processor.process_file("image.png", b"PNGDATA")

    with pytest.raises(DocumentProcessingError, match="size limit"):
        processor.process_file("large.txt", b"a" * 2048)

    with pytest.raises(DocumentProcessingError, match="valid PDF"):
        processor.process_file("corrupt.pdf", b"not actually a pdf file")

    with pytest.raises(DocumentProcessingError, match="no readable text"):
        processor.process_file("whitespace.txt", b"   \n\t\n  ")


def test_rejects_blank_and_encrypted_pdfs() -> None:
    processor = DocumentProcessor()

    blank_pdf = _build_pdf_bytes([""])
    with pytest.raises(DocumentProcessingError, match="no extractable text"):
        processor.process_file("scanned.pdf", blank_pdf)

    encrypted_pdf = _build_pdf_bytes(["Secret text"], encrypt_password="secret-password")
    with pytest.raises(DocumentProcessingError, match="password-protected|encrypted"):
        processor.process_file("locked.pdf", encrypted_pdf)


def test_batch_processing_isolates_invalid_files() -> None:
    processor = DocumentProcessor()
    files = [
        ("valid.txt", b"Valid document content for indexing."),
        ("bad.exe", b"MZ\x90\x00"),
        ("empty.txt", b""),
    ]

    valid_docs, errors = processor.process_files(files)
    assert len(valid_docs) == 1
    assert valid_docs[0].document_name == "valid.txt"
    assert len(errors) == 2
