"""
RAG (Retrieval-Augmented Generation) pipeline for AI Semester Notes Assistant.

Handles PDF text extraction, page-preserving chunking, semantic embeddings
via Sentence Transformers, cosine-similarity retrieval with NumPy, and
strictly grounded answer generation via the Groq API (OpenAI-compatible SDK).
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"

NOT_FOUND_MESSAGE = "Not found in your notes."

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.25


# ---------------------------------------------------------------------------
# Custom exceptions (beginner-friendly messages, no raw tracebacks in UI)
# ---------------------------------------------------------------------------


class RAGError(Exception):
    """Base exception for all RAG pipeline errors."""


class MissingAPIKeyError(RAGError):
    """Raised when GROQ_API_KEY is missing or still set to a placeholder."""


class EmbeddingModelError(RAGError):
    """Raised when the Sentence Transformer model cannot be loaded or run."""


class PDFProcessingError(RAGError):
    """Raised when a PDF cannot be read or contains no extractable text."""


class LLMGenerationError(RAGError):
    """Raised when the Groq API call fails."""


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextChunk:
    """A single text chunk extracted from a specific PDF page."""

    text: str
    filename: str
    page_number: int
    chunk_index: int


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: TextChunk
    similarity: float


@dataclass
class PDFProcessResult:
    """Summary and extracted chunks from processing one or more PDFs."""

    chunks: list[TextChunk] = field(default_factory=list)
    total_files: int = 0
    total_pages: int = 0
    processed_files: list[str] = field(default_factory=list)
    skipped_files: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class AnswerResult:
    """Final answer returned to the UI along with its supporting sources."""

    answer: str
    found: bool
    sources: list[RetrievedChunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# API key loading
# ---------------------------------------------------------------------------


def get_groq_api_key(streamlit_secrets: Mapping[str, Any] | None = None) -> str:
    """
    Resolve GROQ_API_KEY from local .env / environment or Streamlit secrets.

    Checks environment variables first (populated via python-dotenv), then
    falls back to ``st.secrets["GROQ_API_KEY"]`` for Streamlit Community Cloud.
    """
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key and streamlit_secrets is not None:
        try:
            secret_val = streamlit_secrets.get("GROQ_API_KEY", "")
            if isinstance(secret_val, str):
                api_key = secret_val.strip()
        except Exception:
            # st.secrets raises if no secrets.toml exists locally; ignore cleanly.
            api_key = ""

    if not api_key or api_key == "your_groq_api_key_here":
        raise MissingAPIKeyError(
            "GROQ_API_KEY is not configured. Add it to your local .env file "
            "or to Streamlit Cloud Secrets before asking questions."
        )
    return api_key


# ---------------------------------------------------------------------------
# PDF extraction & chunking
# ---------------------------------------------------------------------------


def _clean_text(raw_text: str) -> str:
    """Normalize whitespace while keeping readable paragraph breaks."""
    text = raw_text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> list[tuple[int, str]]:
    """
    Extract text per page from PDF bytes, preserving 1-indexed page numbers.

    Returns a list of ``(page_number, page_text)`` tuples for non-empty pages.
    Raises ``PDFProcessingError`` for invalid, encrypted, empty, or scanned PDFs.
    """
    if not file_bytes:
        raise PDFProcessingError(f"'{filename}' is empty (0 bytes).")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except (PdfReadError, Exception) as exc:
        raise PDFProcessingError(
            f"'{filename}' could not be read as a valid PDF file."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise PDFProcessingError(
                    f"'{filename}' is password-protected and cannot be read."
                )
        except PDFProcessingError:
            raise
        except Exception as exc:
            raise PDFProcessingError(
                f"'{filename}' is encrypted and could not be unlocked."
            ) from exc

    if len(reader.pages) == 0:
        raise PDFProcessingError(f"'{filename}' has no pages.")

    pages_text: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        cleaned = _clean_text(raw)
        if cleaned:
            pages_text.append((page_num, cleaned))

    if not pages_text:
        raise PDFProcessingError(
            f"'{filename}' contains no extractable text "
            "(it may be empty or a scanned image PDF)."
        )

    return pages_text


def chunk_text(
    text: str,
    filename: str,
    page_number: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    start_index: int = 0,
) -> list[TextChunk]:
    """
    Split a page's text into overlapping chunks while preserving metadata.

    Tries to break at sentence or word boundaries so chunks stay readable.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[TextChunk] = []
    start = 0
    text_len = len(cleaned)
    chunk_idx = start_index

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Prefer breaking cleanly at a sentence or word boundary when not at EOF.
        if end < text_len:
            window = cleaned[start:end]
            sentence_break = max(window.rfind(". "), window.rfind("\n"))
            if sentence_break > chunk_size // 2:
                end = start + sentence_break + 1
            else:
                space_break = window.rfind(" ")
                if space_break > chunk_size // 2:
                    end = start + space_break

        chunk_str = cleaned[start:end].strip()
        if chunk_str:
            chunks.append(
                TextChunk(
                    text=chunk_str,
                    filename=filename,
                    page_number=page_number,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


def process_pdfs(
    uploaded_files: list[tuple[str, bytes]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> PDFProcessResult:
    """
    Extract and chunk text from multiple uploaded ``(filename, bytes)`` pairs.

    Valid PDFs are added to ``processed_files``; invalid, empty, or scanned
    PDFs are recorded in ``skipped_files`` with a clear reason.
    """
    result = PDFProcessResult(total_files=len(uploaded_files))

    for filename, file_bytes in uploaded_files:
        try:
            pages = extract_text_from_pdf(file_bytes, filename)
        except PDFProcessingError as exc:
            result.skipped_files.append((filename, str(exc)))
            continue

        result.processed_files.append(filename)
        result.total_pages += len(pages)

        file_chunk_index = 0
        for page_number, page_text in pages:
            page_chunks = chunk_text(
                text=page_text,
                filename=filename,
                page_number=page_number,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                start_index=file_chunk_index,
            )
            result.chunks.extend(page_chunks)
            file_chunk_index += len(page_chunks)

    return result


# ---------------------------------------------------------------------------
# Embeddings & cosine similarity retrieval
# ---------------------------------------------------------------------------


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the Sentence Transformer model and wrap errors cleanly."""
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingModelError(
            f"Failed to load embedding model '{model_name}': {exc}"
        ) from exc


def generate_embeddings(texts: list[str], model: Any) -> np.ndarray:
    """Generate L2-normalized float32 embeddings for a list of strings."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    try:
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)
    except Exception as exc:
        raise EmbeddingModelError(
            f"Could not generate semantic embeddings: {exc}"
        ) from exc


def cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a 1D query vector and a 2D matrix."""
    if doc_matrix.size == 0 or query_vec.size == 0:
        return np.array([], dtype=np.float32)

    query_norm = float(np.linalg.norm(query_vec))
    if query_norm == 0.0:
        return np.zeros(doc_matrix.shape[0], dtype=np.float32)

    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    safe_doc_norms = np.where(doc_norms == 0.0, 1.0, doc_norms)

    similarities = (doc_matrix @ query_vec) / (safe_doc_norms * query_norm)
    # Zero out rows whose original norm was 0.
    similarities = np.where(doc_norms == 0.0, 0.0, similarities)
    return similarities.astype(np.float32)


def retrieve_relevant_chunks(
    question: str,
    chunks: list[TextChunk],
    chunk_embeddings: np.ndarray,
    model: Any,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[RetrievedChunk]:
    """
    Embed the user's question and return the most relevant chunks above threshold.
    """
    if not question.strip() or not chunks or chunk_embeddings.size == 0:
        return []

    query_embedding = generate_embeddings([question.strip()], model)[0]
    scores = cosine_similarity(query_embedding, chunk_embeddings)

    ranked_indices = np.argsort(scores)[::-1][:top_k]
    results: list[RetrievedChunk] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score >= similarity_threshold:
            results.append(RetrievedChunk(chunk=chunks[int(idx)], similarity=score))

    return results


# ---------------------------------------------------------------------------
# Grounded answer generation via Groq
# ---------------------------------------------------------------------------


def build_rag_prompt(
    question: str, retrieved_chunks: list[RetrievedChunk]
) -> list[dict[str, str]]:
    """Build a strict grounding prompt containing only the retrieved excerpts."""
    context_blocks = []
    for i, item in enumerate(retrieved_chunks, start=1):
        c = item.chunk
        context_blocks.append(
            f"[Source {i} | File: {c.filename} | Page: {c.page_number}]\n{c.text}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are an AI Semester Notes Assistant. Answer the student's question "
        "using ONLY the provided note excerpts below.\n"
        "Rules:\n"
        "1. Do NOT use outside knowledge, assumptions, or information not "
        "explicitly present in the excerpts.\n"
        "2. If the provided excerpts do not contain enough information to answer "
        f"the question, respond with the exact text:\n{NOT_FOUND_MESSAGE}\n"
        "3. Keep the answer clear, accurate, and concise."
    )

    user_prompt = (
        f"Retrieved Note Excerpts:\n{context_text}\n\n"
        f"Student Question: {question.strip()}\n\n"
        "Answer (strictly from the excerpts above):"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def generate_answer(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    api_key: str,
    model_name: str = GROQ_MODEL,
    client: Any | None = None,
) -> AnswerResult:
    """
    Generate an answer from retrieved chunks using the Groq API.

    If no chunks pass the similarity threshold, returns ``NOT_FOUND_MESSAGE``
    without calling the LLM.
    """
    if not retrieved_chunks:
        return AnswerResult(answer=NOT_FOUND_MESSAGE, found=False, sources=[])

    if not api_key or not api_key.strip():
        raise MissingAPIKeyError(
            "GROQ_API_KEY is missing. Please configure it in .env or Streamlit Secrets."
        )

    messages = build_rag_prompt(question, retrieved_chunks)
    groq_client = client or OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)

    try:
        response = groq_client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.0,
            max_tokens=512,
        )
        raw_answer = (response.choices[0].message.content or "").strip()
    except AuthenticationError as exc:
        raise LLMGenerationError(
            "Groq API authentication failed. Please check your GROQ_API_KEY."
        ) from exc
    except RateLimitError as exc:
        raise LLMGenerationError(
            "Groq API rate limit reached. Please wait a moment and try again."
        ) from exc
    except APIConnectionError as exc:
        raise LLMGenerationError(
            "Could not connect to the Groq API. Check your internet connection."
        ) from exc
    except APIError as exc:
        raise LLMGenerationError(f"Groq API error: {exc}") from exc
    except Exception as exc:
        raise LLMGenerationError(
            f"Unexpected error while generating answer: {exc}"
        ) from exc

    if not raw_answer or raw_answer.lower().rstrip(".") == NOT_FOUND_MESSAGE.lower().rstrip("."):
        return AnswerResult(answer=NOT_FOUND_MESSAGE, found=False, sources=[])

    return AnswerResult(answer=raw_answer, found=True, sources=retrieved_chunks)
