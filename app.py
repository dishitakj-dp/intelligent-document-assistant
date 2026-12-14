"""Streamlit web application for the Intelligent Document Assistant."""

from __future__ import annotations

import os
import uuid
from typing import Any

import chromadb
import streamlit as st
from chromadb.config import Settings

from config import AppConfig, load_config
from document_processor import DocumentProcessor, compute_file_hash
from embedding_manager import EmbeddingManager
from rag_pipeline import RAGPipeline, RAGResponse, SourceCitation
from vector_store import VectorStoreManager

st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sync_streamlit_secrets_to_env() -> None:
    """Safely read Streamlit secrets into environment variables if not already set."""
    secret_keys = (
        "LLM_PROVIDER",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "EMBEDDING_MODEL_NAME",
    )
    try:
        secrets_obj = st.secrets
        for key in secret_keys:
            if not os.getenv(key) and key in secrets_obj:
                value = str(secrets_obj[key]).strip()
                if value:
                    os.environ[key] = value
    except Exception:
        pass


@st.cache_resource(show_spinner=False)
def get_embedding_manager(model_name: str) -> EmbeddingManager:
    """Cache a single lazy-loaded EmbeddingManager across reruns and sessions."""
    return EmbeddingManager(model_name=model_name)


@st.cache_resource(show_spinner=False)
def get_chroma_client() -> chromadb.ClientAPI:
    """Cache an in-memory ChromaDB client; sessions remain isolated per collection."""
    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))


def _init_session_state(config: AppConfig) -> None:
    """Initialize per-session state without sharing documents across sessions."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "processed_docs" not in st.session_state:
        st.session_state.processed_docs = {}

    if "upload_feedback" not in st.session_state:
        st.session_state.upload_feedback = []

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    if "vector_store" not in st.session_state:
        embedding_manager = get_embedding_manager(config.embedding_model_name)
        chroma_client = get_chroma_client()
        st.session_state.vector_store = VectorStoreManager(
            session_id=st.session_state.session_id,
            embedding_manager=embedding_manager,
            client=chroma_client,
        )


def _render_citations(citations: list[SourceCitation]) -> None:
    """Render expandable source verification excerpts under an assistant message."""
    if not citations:
        return

    with st.expander(f"Source Citations & Retrieved Excerpts ({len(citations)})", expanded=False):
        for idx, citation in enumerate(citations, start=1):
            page_text = (
                f"Page {citation.page_number}"
                if citation.page_number is not None and citation.page_number > 0
                else "Text File"
            )
            relevance_pct = max(0.0, min(100.0, citation.similarity_score * 100.0))
            st.markdown(
                f"**[{idx}] {citation.document_name}** — {page_text} · "
                f"Chunk #{citation.chunk_index + 1} · Relevance: `{relevance_pct:.0f}%`"
            )
            st.info(citation.excerpt)


def _process_uploaded_files(
    uploaded_files: list[Any],
    config: AppConfig,
) -> None:
    """Validate, extract, chunk, and embed newly uploaded files."""
    if not uploaded_files:
        st.warning("Please select at least one PDF or TXT file before processing.")
        return

    if len(uploaded_files) > config.max_files_per_upload:
        st.error(
            f"Too many files selected ({len(uploaded_files)}). "
            f"Maximum allowed per batch is {config.max_files_per_upload}."
        )
        return

    processor = DocumentProcessor(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        max_file_size_bytes=config.max_file_size_bytes,
        allowed_extensions=config.allowed_extensions,
    )
    vector_store: VectorStoreManager = st.session_state.vector_store
    processed_docs: dict[str, dict[str, Any]] = st.session_state.processed_docs

    files_to_process: list[tuple[str, bytes]] = []
    skipped_names: list[str] = []

    for uploaded in uploaded_files:
        raw_bytes = uploaded.getvalue()
        if raw_bytes:
            file_hash = compute_file_hash(raw_bytes)
            if file_hash in processed_docs or vector_store.has_document(file_hash):
                skipped_names.append(uploaded.name)
                continue
        files_to_process.append((uploaded.name, raw_bytes))

    feedback_messages: list[tuple[str, str]] = []

    if skipped_names:
        feedback_messages.append(
            (
                "info",
                f"Skipped {len(skipped_names)} unchanged document(s) already indexed: "
                + ", ".join(skipped_names),
            )
        )

    if files_to_process:
        with st.spinner("Extracting text, generating embeddings, and indexing documents..."):
            valid_docs, errors = processor.process_files(files_to_process)

            for doc in valid_docs:
                try:
                    added_chunks = vector_store.add_document(doc)
                    processed_docs[doc.doc_hash] = {
                        "document_name": doc.document_name,
                        "file_type": doc.file_type.upper(),
                        "page_count": doc.page_count,
                        "chunk_count": len(doc.chunks),
                        "char_count": doc.char_count,
                    }
                    feedback_messages.append(
                        (
                            "success",
                            f"Indexed **{doc.document_name}** ({len(doc.chunks)} chunks"
                            + (
                                f", {doc.page_count} page(s)"
                                if doc.file_type == "pdf"
                                else ""
                            )
                            + f", {added_chunks} vectors stored).",
                        )
                    )
                except Exception as exc:
                    feedback_messages.append(
                        ("error", f"Failed to index '{doc.document_name}': {exc}")
                    )

            for filename, err_msg in errors:
                feedback_messages.append(("error", f"{filename}: {err_msg}"))

    st.session_state.upload_feedback = feedback_messages


def _render_sidebar(config: AppConfig) -> tuple[str, int, float, bool]:
    """Render sidebar controls for document upload, status, and settings."""
    with st.sidebar:
        st.header("Document Knowledge Base")
        st.caption(
            f"Upload PDF or TXT files (up to {config.max_file_size_mb} MB per file)."
        )

        uploaded_files = st.file_uploader(
            "Select documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key=f"doc_uploader_{st.session_state.uploader_key}",
            help="Supported formats: PDF and plain text (.txt).",
        )

        if uploaded_files:
            st.caption(
                "Selected: " + ", ".join(f"`{file.name}`" for file in uploaded_files)
            )

        if st.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
            disabled=not bool(uploaded_files),
        ):
            _process_uploaded_files(uploaded_files or [], config)

        for level, message in st.session_state.upload_feedback:
            if level == "success":
                st.success(message)
            elif level == "info":
                st.info(message)
            else:
                st.error(message)

        st.divider()

        vector_store: VectorStoreManager = st.session_state.vector_store
        processed_docs: dict[str, dict[str, Any]] = st.session_state.processed_docs
        total_chunks = vector_store.get_chunk_count()

        col_docs, col_chunks = st.columns(2)
        col_docs.metric("Documents", len(processed_docs))
        col_chunks.metric("Chunks", total_chunks)

        if processed_docs:
            st.subheader("Indexed Files")
            for doc_info in processed_docs.values():
                pages_label = (
                    f"{doc_info['page_count']}p · "
                    if doc_info["file_type"] == "PDF"
                    else ""
                )
                st.markdown(
                    f"- **{doc_info['document_name']}** "
                    f"(`{doc_info['file_type']}`, {pages_label}{doc_info['chunk_count']} chunks)"
                )
        else:
            st.info("No documents indexed in this session yet.")

        st.divider()

        st.subheader("Generation Settings")
        available_providers = []
        if config.has_llm_credentials("openai"):
            available_providers.append("openai")
        if config.has_llm_credentials("gemini"):
            available_providers.append("gemini")

        if available_providers:
            default_idx = (
                available_providers.index(config.normalized_provider)
                if config.normalized_provider in available_providers
                else 0
            )
            selected_provider = st.selectbox(
                "LLM Provider",
                options=available_providers,
                index=default_idx,
                format_func=lambda p: (
                    f"OpenAI ({config.openai_model})"
                    if p == "openai"
                    else f"Google Gemini ({config.gemini_model})"
                ),
            )
            force_retrieval_only = st.checkbox(
                "Retrieval-Only Mode (skip LLM)",
                value=False,
                help="Inspect semantic search results without calling an external LLM API.",
            )
            if not force_retrieval_only:
                st.success(f"Connected to {selected_provider.upper()} API")
        else:
            selected_provider = config.normalized_provider
            force_retrieval_only = True
            st.warning(
                "Retrieval-Only Demo Mode: no LLM API key detected. "
                "Add `OPENAI_API_KEY` or `GEMINI_API_KEY` to `.env` for full answers."
            )

        with st.expander("Retrieval Parameters", expanded=False):
            top_k = st.slider(
                "Top-K Retrieved Chunks",
                min_value=1,
                max_value=8,
                value=min(8, max(1, config.top_k_results)),
            )
            min_similarity = st.slider(
                "Minimum Similarity Threshold",
                min_value=0.0,
                max_value=0.7,
                value=min(0.7, max(0.0, config.min_similarity_score)),
                step=0.05,
            )

        st.divider()

        col_clear_chat, col_reset_docs = st.columns(2)
        if col_clear_chat.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

        if col_reset_docs.button("Reset Docs", use_container_width=True):
            vector_store.clear_session()
            st.session_state.processed_docs = {}
            st.session_state.upload_feedback = []
            st.session_state.uploader_key += 1
            st.rerun()

    return selected_provider, top_k, min_similarity, force_retrieval_only


def main() -> None:
    """Run the Streamlit Intelligent Document Assistant application."""
    _sync_streamlit_secrets_to_env()
    config = load_config()
    _init_session_state(config)

    selected_provider, top_k, min_similarity, force_retrieval_only = _render_sidebar(config)

    st.title("📄 Intelligent Document Assistant")
    st.markdown(
        "Ask natural-language questions and receive answers grounded strictly in your "
        "uploaded **PDF** and **TXT** documents, complete with verifiable page citations."
    )

    processed_docs: dict[str, dict[str, Any]] = st.session_state.processed_docs
    chat_history: list[dict[str, Any]] = st.session_state.chat_history

    if not processed_docs and not chat_history:
        st.info(
            "**Getting Started:**\n"
            "1. Upload one or more `.pdf` or `.txt` files in the sidebar.\n"
            "2. Click **Process Documents** to extract text, build chunks, and generate local embeddings.\n"
            "3. Ask questions below — every answer is verified against retrieved document excerpts."
        )

    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("error_message"):
                st.warning(message["error_message"])
            if message.get("citations"):
                _render_citations(message["citations"])

    user_query = st.chat_input("Ask a question about your uploaded documents...")

    if user_query:
        cleaned_query = user_query.strip()
        if not cleaned_query:
            st.warning("Please enter a valid question.")
            return

        with st.chat_message("user"):
            st.markdown(cleaned_query)

        prior_turns = [
            {"role": m["role"], "content": m["content"]}
            for m in chat_history
            if m.get("mode") not in {"no_documents", "error"}
        ]

        chat_history.append({"role": "user", "content": cleaned_query})

        pipeline = RAGPipeline(
            vector_store=st.session_state.vector_store,
            config=config,
        )

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating grounded answer..."):
                response: RAGResponse = pipeline.answer_question(
                    query=cleaned_query,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    chat_history=prior_turns,
                    provider_override=selected_provider,
                    force_retrieval_only=force_retrieval_only,
                )

            st.markdown(response.answer)
            if response.error_message:
                st.warning(response.error_message)
            if response.citations:
                _render_citations(response.citations)

        chat_history.append(
            {
                "role": "assistant",
                "content": response.answer,
                "citations": response.citations,
                "mode": response.mode,
                "error_message": response.error_message,
            }
        )


if __name__ == "__main__":
    main()
