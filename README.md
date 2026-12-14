# Intelligent Document Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** web application built with Python, Streamlit, Sentence Transformers, ChromaDB, and OpenAI (with optional Google Gemini support). Users can upload PDF and TXT documents, ask natural-language questions, and receive strictly grounded answers backed by verifiable source citations, page numbers, and retrieved text excerpts.

![System Architecture](assets/architecture.svg)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [RAG Workflow Explanation](#rag-workflow-explanation)
- [Technology Stack](#technology-stack)
- [Project Folder Structure](#project-folder-structure)
- [Installation Instructions](#installation-instructions)
- [Environment Variable Setup](#environment-variable-setup)
- [Running Locally](#running-locally)
- [Executing Tests](#executing-tests)
- [Deployment to Streamlit Community Cloud](#deployment-to-streamlit-community-cloud)
- [Screenshots](#screenshots)
- [Limitations and Future Improvements](#limitations-and-future-improvements)

---

## Project Overview

**Intelligent Document Assistant** enables accurate, transparent question answering over user-supplied PDF and plain-text documents. Rather than relying on a language model's pretraining memory or stuffing entire files into a prompt, the application extracts, cleans, and chunks documents locally, generates dense semantic embeddings using `all-MiniLM-L6-v2`, indexes them in session-isolated ChromaDB collections, and retrieves only the most relevant excerpts to ground each generated answer.

If no API key is configured, the assistant runs seamlessly in **Retrieval-Only Demonstration Mode**, allowing users and reviewers to verify document ingestion, semantic search, similarity scoring, and source citations without incurring any LLM API cost.

---

## Problem Statement

General-purpose LLMs suffer from three critical limitations when applied directly to private or domain-specific documents:

1. **Context Window & Cost Bottlenecks**: Sending entire multi-page PDFs on every question is expensive, slow, and exceeds token budgets as document collections grow.
2. **Hallucinations**: Standard LLMs can fabricate plausible-sounding facts when asked about details missing from a prompt.
3. **Lack of Verifiability**: Without explicit page numbers and verbatim source excerpts, users cannot audit whether a generated answer truly reflects the underlying document.

This project addresses all three challenges through semantic chunk retrieval, similarity thresholding, strict grounding instructions, and structured citation rendering.

---

## Key Features

- **Multi-Document Upload & Validation**: Supports multiple `.pdf` and `.txt` files with extension checks, byte-size limits, empty-file detection, and SHA-256 deduplication so unchanged files are never reprocessed redundantly.
- **Resilient Text Extraction & Chunking**: Normalizes Unicode, fixes PDF line-break hyphenation, preserves document names and PDF page numbers as metadata, and splits text into overlapping semantic chunks. Handles encrypted, corrupted, binary, and scanned/empty files gracefully.
- **Local Semantic Embeddings**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) lazy-loaded and cached via `@st.cache_resource` — no external paid embedding API required.
- **Session-Isolated Vector Store**: Stores embeddings in ChromaDB using per-session collections (`ida_<hash>`) combined with `session_id` metadata filters so documents from separate sessions never mix.
- **Grounded RAG & Honest Refusal**: Enforces strict context-only answering. When retrieved chunks fall below the similarity threshold or lack sufficient evidence, the assistant explicitly responds:
  > *"I couldn't find sufficient information in the uploaded documents to answer this question."*
- **Verifiable Source Citations**: Displays document name, page number (when available), chunk index, similarity percentage, and verbatim retrieved text excerpts beneath every answer.
- **Multi-Provider & Retrieval-Only Mode**: Supports OpenAI (`gpt-4o-mini` by default), optional Google Gemini (`gemini-2.5-flash`), and an automatic **Retrieval-Only Demonstration Mode** when no API key is set.

---

## System Architecture

The codebase separates concerns across focused, testable Python modules:

- [`config.py`](config.py): Loads `.env` / environment settings into an immutable `AppConfig` dataclass while protecting API keys from appearing in `repr()`, logs, or UI elements.
- [`document_processor.py`](document_processor.py): Validates uploads, extracts text per PDF page via `pypdf` (or decodes TXT with encoding fallbacks), cleans text, and splits content into overlapping chunks with metadata.
- [`embedding_manager.py`](embedding_manager.py): Lazy-loads `SentenceTransformer` (`all-MiniLM-L6-v2`) on first use and computes L2-normalized 384-dimensional embeddings.
- [`vector_store.py`](vector_store.py): Manages session-scoped ChromaDB collections, SHA-256 deduplication, cosine similarity search, and session cleanup.
- [`rag_pipeline.py`](rag_pipeline.py): Coordinates retrieval, similarity filtering, grounded prompt construction, OpenAI/Gemini/mocked LLM calls, error sanitization, and `SourceCitation` assembly.
- [`app.py`](app.py): Streamlit conversational interface, sidebar document manager, cached resource lifecycle, and expandable source citation cards.

---

## RAG Workflow Explanation

### Why Retrieval + Embeddings Instead of Sending Full Documents?

Sending an entire 50-page PDF inside every LLM prompt wastes tokens, increases latency, degrades attention over long contexts ("lost in the middle"), and breaks once a corpus grows past the model's context limit.

Instead, this application follows a two-stage RAG architecture:

1. **Offline/Upload Indexing Stage**:
   - Each uploaded file is validated and parsed page-by-page.
   - Text is cleaned and split into overlapping chunks (default `800` characters with `150` characters of overlap) so sentences spanning chunk boundaries remain intact.
   - A local embedding model (`all-MiniLM-L6-v2`) converts each chunk into a normalized 384-dimensional vector capturing semantic meaning.
   - Vectors and metadata (`document_name`, `page_number`, `chunk_index`, `session_id`, `doc_hash`) are stored in ChromaDB.

2. **Query & Grounded Generation Stage**:
   - When the user asks a question, only the query text is embedded using the same local model.
   - ChromaDB performs cosine similarity search restricted strictly to the user's `session_id` and returns the Top-K most relevant chunks exceeding `MIN_SIMILARITY_SCORE`.
   - If no chunks meet the relevance threshold, the LLM is not called and the insufficient-evidence response is returned immediately.
   - Otherwise, only those top excerpts (labeled with source file and page number) are sent to the LLM with a strict grounding system prompt.
   - The final answer is displayed alongside expandable source cards containing the exact retrieved passages.

---

## Technology Stack

| Component | Technology | Why Selected |
| :--- | :--- | :--- |
| **Language** | Python 3.12+ | Modern typing, performance, and Streamlit Cloud support |
| **Frontend UI** | Streamlit | Rapid, clean conversational UI with built-in caching and file uploads |
| **PDF Extraction** | `pypdf` | Lightweight, pure-Python PDF text and page extraction |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Fast, accurate, 384-d local embeddings with zero API cost |
| **Vector Database** | `chromadb` | Simple embedded vector database with cosine HNSW search and metadata filtering |
| **LLM Integration** | `openai` (optional `google-genai`) | Direct, transparent SDK integration without heavy framework overhead |
| **Configuration** | `python-dotenv` | Clean environment-variable configuration for local and cloud runs |
| **Testing** | `pytest` | Industry-standard automated testing framework |

---

## Project Folder Structure

```text
Intelligent_Document_Assistant/
│
├── app.py                         # Streamlit frontend and session lifecycle
├── config.py                      # Environment variables and AppConfig dataclass
├── document_processor.py          # Validation, extraction, cleaning, and chunking
├── embedding_manager.py           # Lazy-loaded SentenceTransformer embeddings
├── vector_store.py                # Session-isolated ChromaDB storage & search
├── rag_pipeline.py                # Retrieval, prompt building, LLM & citations
├── requirements.txt               # Pinned compatible dependencies
├── README.md                      # Project documentation
├── .gitignore                     # Excludes venvs, secrets, caches, and temp DBs
├── .env.example                   # Template environment configuration
├── assets/
│   └── architecture.svg           # System architecture diagram
└── tests/
    ├── __init__.py
    ├── test_document_processor.py # PDF/TXT extraction, chunking, validation tests
    ├── test_vector_store.py       # Embeddings, ChromaDB retrieval, session isolation
    └── test_rag_pipeline.py       # Grounded RAG, mocks, insufficient-info, errors
```

---

## Installation Instructions

### Prerequisites

- Python **3.12** (compatible with Python 3.12+)
- `pip` and `git`

### Setup

1. **Clone the repository**:
   ```bash
   git clone <your-repository-url>
   cd "Intelligent Document Assistant"
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\activate         # Windows
   ```

3. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Environment Variable Setup

1. Copy the example configuration file:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your API key (optional — if left blank, the app runs in **Retrieval-Only Demonstration Mode**):
   ```dotenv
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-your-openai-key-here
   OPENAI_MODEL=gpt-4o-mini

   # Optional: switch LLM_PROVIDER=gemini to use Google Gemini
   GEMINI_API_KEY=
   GEMINI_MODEL=gemini-2.5-flash
   ```

> **Security Note:** Never commit `.env` or `.streamlit/secrets.toml` to Git. Both are excluded in `.gitignore`.

---

## Running Locally

Start the Streamlit server from the project root:

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

1. Upload one or more `.pdf` or `.txt` files in the sidebar.
2. Click **Process Documents** to extract text, chunk pages, and compute embeddings.
3. Ask questions in the main chat box and inspect **Source Citations & Retrieved Excerpts** below each response.

---

## Executing Tests

Run the full automated test suite with `pytest`:

```bash
pytest -v
```

> **Note:** On the first test run, `test_embedding_manager_real_model_generates_normalized_vectors` downloads the `all-MiniLM-L6-v2` weights (~90 MB) once and caches them locally. All LLM tests run deterministically with mocked LLM clients and require no API key.

---

## Deployment to Streamlit Community Cloud

1. Push this repository to GitHub (verify `.env` and `.venv` are not committed).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings**, select **Python 3.12**.
5. In **App settings → Secrets**, add your environment variables in TOML format:
   ```toml
   LLM_PROVIDER = "openai"
   OPENAI_API_KEY = "sk-..."
   OPENAI_MODEL = "gpt-4o-mini"
   ```
   *(If omitted, the deployed app starts in Retrieval-Only Demonstration Mode.)*
6. Click **Deploy**.

---

## Screenshots

> Add captured screenshots to `assets/` and update the links below before publishing.

| View | Preview Placeholder |
| :--- | :--- |
| **Document Upload & Processing** | `![Sidebar Upload](assets/screenshot_upload.png)` *(Placeholder)* |
| **Grounded Q&A with Citations** | `![Chat & Citations](assets/screenshot_chat.png)` *(Placeholder)* |
| **Retrieval-Only Demo Mode** | `![Retrieval Demo](assets/screenshot_retrieval_mode.png)` *(Placeholder)* |

---

## Limitations and Future Improvements

### Current Limitations
- **Scanned / Image-Only PDFs**: `pypdf` extracts embedded text layers; image-only PDFs without OCR text yield an informative error message.
- **Session-Scoped Ephemeral Storage**: Documents are stored in memory per user session for privacy and free-tier cloud compatibility, so refreshing the browser tab starts a fresh session.
- **Single-Query Semantic Search**: Uses dense vector similarity without hybrid BM25 keyword re-ranking.

### Future Improvements
- Add optional OCR fallback (`pytesseract` / `pdf2image`) for scanned PDFs.
- Add hybrid retrieval combining BM25 lexical matching with dense embeddings and cross-encoder re-ranking.
- Support additional formats such as `.docx` and `.md`.
- Add streaming token responses for lower perceived latency.
