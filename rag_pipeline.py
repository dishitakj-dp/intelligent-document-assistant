"""Retrieval-Augmented Generation (RAG) pipeline and source attribution.

Coordinates semantic retrieval from ChromaDB, strictly grounded prompt
construction, LLM answer generation (OpenAI or optional Gemini), graceful
retrieval-only fallback mode, and structured source citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol

from config import INSUFFICIENT_INFO_RESPONSE, AppConfig
from vector_store import RetrievedChunk, VectorStoreManager

SYSTEM_PROMPT = f"""You are a strictly grounded Intelligent Document Assistant.
Your job is to answer the user's question using ONLY the provided Context Excerpts from uploaded documents.

Strict Rules:
1. Base every claim strictly on facts explicitly stated in the Context Excerpts below.
2. Do NOT use outside knowledge, assumptions, or unstated extrapolation.
3. If the Context Excerpts do not contain sufficient information to answer the question reliably, respond with the exact sentence:
"{INSUFFICIENT_INFO_RESPONSE}"
4. Be concise, accurate, and clear. When helpful, mention the source document name or page number inline.
5. Never fabricate citations, numbers, dates, or quotes."""


class LLMClient(Protocol):
    """Protocol for pluggable LLM backends (including test mocks)."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        """Generate a completion given system and user prompts."""


class LLMGenerationError(Exception):
    """Raised when an external LLM API call fails."""


@dataclass(frozen=True)
class SourceCitation:
    """Source verification record tied to a retrieved document chunk."""

    document_name: str
    page_number: Optional[int]
    chunk_index: int
    excerpt: str
    similarity_score: float

    def format_label(self) -> str:
        """Format a concise human-readable citation label."""
        if self.page_number is not None and self.page_number > 0:
            return f"{self.document_name} (Page {self.page_number})"
        return f"{self.document_name} (Text file)"


@dataclass(frozen=True)
class RAGResponse:
    """Complete output of a RAG query including grounded answer and citations."""

    answer: str
    citations: list[SourceCitation]
    mode: str  # "llm" | "retrieval_only" | "insufficient_info" | "no_documents" | "error"
    provider: str
    model: str
    error_message: Optional[str] = None


def _sanitize_error_message(exc: Exception, secret_values: tuple[str, ...]) -> str:
    """Ensure no API key or secret token ever leaks into surfaced error text."""
    msg = str(exc)
    for secret in secret_values:
        if secret and len(secret) > 4:
            msg = msg.replace(secret, "[REDACTED]")
    msg = re.sub(r"sk-[A-Za-z0-9_\-]{8,}", "[REDACTED_KEY]", msg)
    msg = re.sub(r"AIza[A-Za-z0-9_\-]{10,}", "[REDACTED_KEY]", msg)
    return msg


class OpenAILLMClient:
    """OpenAI Chat Completions wrapper."""

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise ValueError("OpenAI API key is required.")
        self._api_key = api_key
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self._api_key, timeout=30.0)
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content if response.choices else ""
            return (content or "").strip()
        except Exception as exc:
            safe_msg = _sanitize_error_message(exc, (self._api_key,))
            raise LLMGenerationError(f"OpenAI request failed: {safe_msg}") from exc


class GeminiLLMClient:
    """Optional Google Gemini wrapper using the official google-genai SDK."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise ValueError("Gemini API key is required.")
        self._api_key = api_key
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self._api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            return (getattr(response, "text", "") or "").strip()
        except Exception as exc:
            safe_msg = _sanitize_error_message(exc, (self._api_key,))
            raise LLMGenerationError(f"Gemini request failed: {safe_msg}") from exc


def format_context_excerpts(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks with metadata headers for grounded LLM prompting."""
    formatted_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_info = (
            f"Page: {chunk.page_number}"
            if chunk.page_number is not None and chunk.page_number > 0
            else "Page: N/A (TXT)"
        )
        header = (
            f"[Excerpt {idx} | Source: {chunk.document_name} | "
            f"{page_info} | Similarity: {chunk.similarity_score:.2f}]"
        )
        formatted_blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(formatted_blocks)


def build_user_prompt(
    query: str,
    chunks: list[RetrievedChunk],
    chat_history: Optional[list[dict[str, str]]] = None,
) -> str:
    """Construct the user prompt with optional recent conversation context and excerpts."""
    context_text = format_context_excerpts(chunks)
    sections: list[str] = []

    if chat_history:
        recent_turns = chat_history[-4:]
        history_lines = []
        for turn in recent_turns:
            role = turn.get("role", "user").capitalize()
            content = (turn.get("content") or "").strip()
            if content:
                history_lines.append(f"{role}: {content}")
        if history_lines:
            sections.append(
                "Recent Conversation Context (for pronoun/reference resolution only; "
                "do NOT treat prior replies as facts unless supported by excerpts):\n"
                + "\n".join(history_lines)
            )

    sections.append(f"Context Excerpts:\n{context_text}")
    sections.append(f"Question:\n{query.strip()}")
    sections.append(
        "Answer (rely strictly on Context Excerpts above; if insufficient, say: "
        f'"{INSUFFICIENT_INFO_RESPONSE}"):'
    )
    return "\n\n".join(sections)


def _is_insufficient_response(answer: str) -> bool:
    """Detect whether the LLM signaled insufficient evidence."""
    normalized = answer.strip().lower().rstrip(".")
    target = INSUFFICIENT_INFO_RESPONSE.lower().rstrip(".")
    return normalized == target or target in normalized


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation coordinator."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        config: AppConfig,
        llm_client: Optional[LLMClient | Callable[[str, str], str]] = None,
    ) -> None:
        self.vector_store = vector_store
        self.config = config
        self._custom_llm_client = llm_client

    def _resolve_llm_client(
        self, provider_override: Optional[str] = None
    ) -> tuple[Optional[Any], str, str]:
        """Resolve active LLM client, provider name, and model identifier."""
        if self._custom_llm_client is not None:
            provider = (provider_override or self.config.normalized_provider).lower()
            model = self.config.active_model(provider)
            return self._custom_llm_client, provider, model

        provider = (provider_override or self.config.normalized_provider).lower()
        if provider not in {"openai", "gemini"}:
            provider = "openai"

        model = self.config.active_model(provider)
        api_key = self.config.active_api_key(provider)
        if not api_key:
            return None, provider, model

        if provider == "gemini":
            return GeminiLLMClient(api_key=api_key, model=model), provider, model
        return OpenAILLMClient(api_key=api_key, model=model), provider, model

    def answer_question(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        chat_history: Optional[list[dict[str, str]]] = None,
        provider_override: Optional[str] = None,
        force_retrieval_only: bool = False,
    ) -> RAGResponse:
        """Retrieve relevant document chunks and generate a grounded answer."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Please enter a non-empty question.")

        effective_top_k = top_k if top_k is not None else self.config.top_k_results
        effective_min_sim = (
            min_similarity
            if min_similarity is not None
            else self.config.min_similarity_score
        )
        provider = (provider_override or self.config.normalized_provider).lower()
        model = self.config.active_model(provider)

        if self.vector_store.get_chunk_count() == 0:
            return RAGResponse(
                answer="No processed documents are available in this session yet. Please upload and process at least one PDF or TXT document in the sidebar.",
                citations=[],
                mode="no_documents",
                provider=provider,
                model=model,
            )

        retrieved_chunks = self.vector_store.similarity_search(
            query=cleaned_query,
            top_k=effective_top_k,
            min_similarity=effective_min_sim,
        )

        if not retrieved_chunks:
            return RAGResponse(
                answer=self.config.insufficient_info_message,
                citations=[],
                mode="insufficient_info",
                provider=provider,
                model=model,
            )

        citations = [
            SourceCitation(
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                excerpt=chunk.text,
                similarity_score=chunk.similarity_score,
            )
            for chunk in retrieved_chunks
        ]

        llm_client, active_provider, active_model = self._resolve_llm_client(
            provider_override=provider
        )

        if force_retrieval_only or llm_client is None:
            retrieval_notice = (
                "**Retrieval-Only Demonstration Mode** — No LLM API key is configured "
                f"for `{active_provider.upper()}` (set `OPENAI_API_KEY` or `GEMINI_API_KEY` "
                "in your `.env` file to enable synthesized natural-language answers).\n\n"
                f"Found **{len(citations)}** relevant excerpt(s) in your uploaded documents. "
                "Review the retrieved source passages below:"
            )
            return RAGResponse(
                answer=retrieval_notice,
                citations=citations,
                mode="retrieval_only",
                provider=active_provider,
                model=active_model,
            )

        user_prompt = build_user_prompt(
            query=cleaned_query,
            chunks=retrieved_chunks,
            chat_history=chat_history,
        )

        try:
            if callable(llm_client) and not hasattr(llm_client, "generate"):
                raw_answer = llm_client(SYSTEM_PROMPT, user_prompt)
            else:
                raw_answer = llm_client.generate(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=self.config.llm_temperature,
                    max_tokens=self.config.llm_max_tokens,
                )
        except LLMGenerationError as exc:
            return RAGResponse(
                answer=(
                    "Unable to generate an LLM answer due to an API error. "
                    "You can still review the retrieved source excerpts below."
                ),
                citations=citations,
                mode="error",
                provider=active_provider,
                model=active_model,
                error_message=str(exc),
            )
        except Exception as exc:
            safe_err = _sanitize_error_message(
                exc,
                (self.config.openai_api_key, self.config.gemini_api_key),
            )
            return RAGResponse(
                answer=(
                    "An unexpected error occurred while contacting the LLM provider. "
                    "You can still inspect the retrieved source excerpts below."
                ),
                citations=citations,
                mode="error",
                provider=active_provider,
                model=active_model,
                error_message=safe_err,
            )

        final_answer = (raw_answer or "").strip()
        if not final_answer:
            return RAGResponse(
                answer=self.config.insufficient_info_message,
                citations=[],
                mode="insufficient_info",
                provider=active_provider,
                model=active_model,
            )

        if _is_insufficient_response(final_answer):
            return RAGResponse(
                answer=self.config.insufficient_info_message,
                citations=[],
                mode="insufficient_info",
                provider=active_provider,
                model=active_model,
            )

        return RAGResponse(
            answer=final_answer,
            citations=citations,
            mode="llm",
            provider=active_provider,
            model=active_model,
        )
