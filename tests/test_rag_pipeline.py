"""Automated tests for the RAG pipeline, citations, and edge cases."""

from __future__ import annotations

import uuid
import chromadb
from chromadb.config import Settings

from config import INSUFFICIENT_INFO_RESPONSE, AppConfig
from document_processor import DocumentProcessor
from embedding_manager import EmbeddingManager
from rag_pipeline import LLMGenerationError, RAGPipeline
from tests.test_document_processor import _build_pdf_bytes
from tests.test_vector_store import DeterministicMockModel
from vector_store import VectorStoreManager


def _create_pipeline_with_docs(
    docs: list[tuple[str, bytes]],
    llm_client=None,
    openai_api_key: str = "test-openai-key",
    min_similarity_score: float = 0.25,
) -> tuple[RAGPipeline, VectorStoreManager]:
    processor = DocumentProcessor(chunk_size=300, chunk_overlap=40)
    emb_manager = EmbeddingManager(model=DeterministicMockModel())
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    store = VectorStoreManager(
        session_id=f"rag-test-{uuid.uuid4().hex}",
        embedding_manager=emb_manager,
        client=client,
    )

    for filename, raw_bytes in docs:
        processed = processor.process_file(filename, raw_bytes)
        store.add_document(processed)

    config = AppConfig(
        openai_api_key=openai_api_key,
        min_similarity_score=min_similarity_score,
        top_k_results=3,
    )
    pipeline = RAGPipeline(vector_store=store, config=config, llm_client=llm_client)
    return pipeline, store


def test_rag_generates_grounded_answer_with_page_citations() -> None:
    captured_prompts: dict[str, str] = {}

    class MockLLM:
        def generate(self, system_prompt, user_prompt, temperature=0.1, max_tokens=800):
            captured_prompts["system"] = system_prompt
            captured_prompts["user"] = user_prompt
            return "Full-time employees receive 20 days of PTO annually (hr_policy.pdf, Page 2)."

    pdf_bytes = _build_pdf_bytes(
        [
            "Welcome to the company onboarding guide.",
            "Employees receive 20 days of paid vacation PTO each calendar year.",
        ]
    )

    pipeline, _ = _create_pipeline_with_docs(
        [("hr_policy.pdf", pdf_bytes)],
        llm_client=MockLLM(),
    )

    response = pipeline.answer_question("How many PTO vacation days do employees get?")

    assert response.mode == "llm"
    assert "20 days" in response.answer
    assert len(response.citations) >= 1
    assert response.citations[0].document_name == "hr_policy.pdf"
    assert any(c.page_number == 2 for c in response.citations)
    assert "Context Excerpts:" in captured_prompts["user"]
    assert "hr_policy.pdf" in captured_prompts["user"]


def test_rag_handles_insufficient_evidence_from_threshold() -> None:
    class NeverCalledLLM:
        def generate(self, system_prompt, user_prompt, temperature=0.1, max_tokens=800):
            raise AssertionError("LLM should not be called when no chunks meet threshold")

    pipeline, _ = _create_pipeline_with_docs(
        [("security.txt", b"Passwords must be 16 characters with MFA.")],
        llm_client=NeverCalledLLM(),
        min_similarity_score=0.99,
    )

    response = pipeline.answer_question("What is the office lunch menu?")
    assert response.mode == "insufficient_info"
    assert response.answer == INSUFFICIENT_INFO_RESPONSE
    assert response.citations == []


def test_rag_handles_insufficient_evidence_from_llm() -> None:
    class RefusingLLM:
        def generate(self, system_prompt, user_prompt, temperature=0.1, max_tokens=800):
            return INSUFFICIENT_INFO_RESPONSE

    pipeline, _ = _create_pipeline_with_docs(
        [("finance.txt", b"Q1 budget allocation was 1.2M for cloud infrastructure.")],
        llm_client=RefusingLLM(),
        min_similarity_score=0.0,
    )

    response = pipeline.answer_question("Who won the 1998 World Cup?")
    assert response.mode == "insufficient_info"
    assert response.answer == INSUFFICIENT_INFO_RESPONSE
    assert response.citations == []


def test_rag_retrieval_only_mode_without_api_key() -> None:
    pipeline, _ = _create_pipeline_with_docs(
        [("security.txt", b"All servers require hardware MFA and encrypted backups.")],
        llm_client=None,
        openai_api_key="",
        min_similarity_score=0.0,
    )

    response = pipeline.answer_question("What are the MFA security rules?")
    assert response.mode == "retrieval_only"
    assert "Retrieval-Only Demonstration Mode" in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].document_name == "security.txt"
    assert "hardware MFA" in response.citations[0].excerpt


def test_rag_handles_llm_api_failure_without_leaking_keys() -> None:
    secret_key = "sk-supersecretkey1234567890"
    gemini_key = "AIzaSyFakeKey1234567890abcdef"

    class FailingLLM:
        def generate(self, system_prompt, user_prompt, temperature=0.1, max_tokens=800):
            raise RuntimeError(
                f"Upstream error using token {secret_key} and {gemini_key}"
            )

    pipeline, _ = _create_pipeline_with_docs(
        [("notes.txt", b"Quarterly revenue increased in Q3.")],
        llm_client=FailingLLM(),
        openai_api_key=secret_key,
        min_similarity_score=0.0,
    )

    response = pipeline.answer_question("What happened to quarterly revenue?")
    assert response.mode == "error"
    assert len(response.citations) == 1
    assert response.error_message is not None
    assert secret_key not in response.error_message
    assert gemini_key not in response.error_message
    assert "[REDACTED" in response.error_message


def test_rag_handles_explicit_llm_generation_error() -> None:
    class ExplicitErrorLLM:
        def generate(self, system_prompt, user_prompt, temperature=0.1, max_tokens=800):
            raise LLMGenerationError("Rate limit exceeded")

    pipeline, _ = _create_pipeline_with_docs(
        [("notes.txt", b"Quarterly revenue increased in Q3.")],
        llm_client=ExplicitErrorLLM(),
        min_similarity_score=0.0,
    )

    response = pipeline.answer_question("What happened to quarterly revenue?")
    assert response.mode == "error"
    assert response.error_message == "Rate limit exceeded"
    assert len(response.citations) == 1


def test_rag_handles_empty_knowledge_base() -> None:
    pipeline, _ = _create_pipeline_with_docs([], llm_client=None, openai_api_key="")
    response = pipeline.answer_question("Summarize the documents.")
    assert response.mode == "no_documents"
    assert "No processed documents" in response.answer
    assert response.citations == []
