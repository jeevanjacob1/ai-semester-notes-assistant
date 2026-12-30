"""
Automated tests for AI Semester Notes Assistant (rag.py and app.py).

Covers all 8 required scenarios:
1. Single PDF upload + question with answer in notes
2. Multiple PDFs upload + question
3. Correct source filename and page number preservation/display
4. Out-of-scope question returning "Not found in your notes."
5. Empty, corrupted, and scanned (no-text) PDFs
6. Empty question submission
7. Missing API key handling
8. Strict grounding (no unsupported outside info)
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

import rag


# ---------------------------------------------------------------------------
# Helpers for generating valid in-memory PDFs in tests
# ---------------------------------------------------------------------------


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a minimal valid multi-page text PDF in memory."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages
    page_obj_nums = []
    next_obj = 3
    page_entries = []

    for page_text in pages:
        content_obj_num = next_obj
        page_obj_num = next_obj + 1
        next_obj += 2
        page_obj_nums.append(page_obj_num)

        stream_str = f"BT /F1 12 Tf 72 720 Td ({_escape_pdf_text(page_text)}) Tj ET"
        stream_bytes = stream_str.encode("latin-1", errors="replace")
        content_obj = (
            f"{content_obj_num} 0 obj\n"
            f"<< /Length {len(stream_bytes)} >>\n"
            f"stream\n"
        ).encode("ascii") + stream_bytes + b"\nendstream\nendobj\n"

        page_obj = (
            f"{page_obj_num} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> "
            f"/Contents {content_obj_num} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")

        page_entries.append((content_obj, page_obj))

    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    catalog = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    pages_root = (
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>\nendobj\n"
    ).encode("ascii")

    objects.append(catalog)
    objects.append(pages_root)
    for content_obj, page_obj in page_entries:
        objects.append(content_obj)
        objects.append(page_obj)

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return buf.getvalue()


def make_blank_pdf_bytes() -> bytes:
    """Create a valid PDF with one blank page (simulates a scanned/empty PDF)."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _mock_groq_client(reply_text: str) -> MagicMock:
    """Return a mock OpenAI-compatible client returning ``reply_text``."""
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=reply_text))]
    )
    return client


@pytest.fixture(scope="module")
def embedding_model():
    """Load the real all-MiniLM-L6-v2 model once for semantic retrieval tests."""
    return rag.load_embedding_model(rag.EMBEDDING_MODEL_NAME)


# ---------------------------------------------------------------------------
# Unit tests for rag.py
# ---------------------------------------------------------------------------


def test_single_pdf_retrieval_and_grounded_answer(embedding_model):
    """Scenario 1 & 3: Single PDF upload, semantic retrieval, and exact page citation."""
    pdf_bytes = make_pdf_bytes(
        [
            "Lecture 1: Introduction to Algorithms. Merge sort has O(n log n) time complexity.",
            "Lecture 2: Graph Traversal. Breadth-First Search uses a queue data structure.",
        ]
    )
    processed = rag.process_pdfs([("algorithms.pdf", pdf_bytes)])

    assert processed.processed_files == ["algorithms.pdf"]
    assert processed.total_pages == 2
    assert len(processed.chunks) == 2

    embeddings = rag.generate_embeddings([c.text for c in processed.chunks], embedding_model)
    retrieved = rag.retrieve_relevant_chunks(
        question="What data structure does Breadth-First Search use?",
        chunks=processed.chunks,
        chunk_embeddings=embeddings,
        model=embedding_model,
    )

    assert len(retrieved) >= 1
    top = retrieved[0]
    assert top.chunk.filename == "algorithms.pdf"
    assert top.chunk.page_number == 2
    assert "queue" in top.chunk.text.lower()

    mock_client = _mock_groq_client("Breadth-First Search uses a queue data structure.")
    answer = rag.generate_answer(
        question="What data structure does Breadth-First Search use?",
        retrieved_chunks=retrieved,
        api_key="gsk_test_key",
        client=mock_client,
    )

    assert answer.found is True
    assert "queue" in answer.answer.lower()
    assert answer.sources[0].chunk.filename == "algorithms.pdf"
    assert answer.sources[0].chunk.page_number == 2


def test_multiple_pdfs_retrieval_and_sources(embedding_model):
    """Scenario 2 & 3: Multiple PDFs uploaded, retrieves from the right file and page."""
    algo_pdf = make_pdf_bytes(
        ["Dynamic programming solves overlapping subproblems using memoization."]
    )
    db_pdf = make_pdf_bytes(
        [
            "Relational databases store data in tables with rows and columns.",
            "Third Normal Form (3NF) removes transitive dependencies from a relation.",
        ]
    )

    processed = rag.process_pdfs([("algo_notes.pdf", algo_pdf), ("db_notes.pdf", db_pdf)])
    assert processed.processed_files == ["algo_notes.pdf", "db_notes.pdf"]
    assert processed.total_pages == 3

    embeddings = rag.generate_embeddings([c.text for c in processed.chunks], embedding_model)
    retrieved = rag.retrieve_relevant_chunks(
        question="What does Third Normal Form remove?",
        chunks=processed.chunks,
        chunk_embeddings=embeddings,
        model=embedding_model,
    )

    assert len(retrieved) >= 1
    assert retrieved[0].chunk.filename == "db_notes.pdf"
    assert retrieved[0].chunk.page_number == 2


def test_out_of_scope_question_returns_not_found(embedding_model):
    """Scenario 4 & 8: Unrelated question fails similarity threshold and returns exact message."""
    pdf_bytes = make_pdf_bytes(
        ["Backpropagation computes gradients of the loss function using the chain rule."]
    )
    processed = rag.process_pdfs([("ml_notes.pdf", pdf_bytes)])
    embeddings = rag.generate_embeddings([c.text for c in processed.chunks], embedding_model)

    retrieved = rag.retrieve_relevant_chunks(
        question="What is the recipe for chocolate chip cookies?",
        chunks=processed.chunks,
        chunk_embeddings=embeddings,
        model=embedding_model,
    )
    assert retrieved == []

    mock_client = _mock_groq_client("Should not be called")
    answer = rag.generate_answer(
        question="What is the recipe for chocolate chip cookies?",
        retrieved_chunks=retrieved,
        api_key="gsk_test_key",
        client=mock_client,
    )

    assert answer.found is False
    assert answer.answer == rag.NOT_FOUND_MESSAGE
    assert answer.sources == []
    mock_client.chat.completions.create.assert_not_called()


def test_llm_refusal_hides_sources():
    """Scenario 8: Even if chunks pass threshold, LLM refusal returns Not found and no sources."""
    chunk = rag.TextChunk(
        text="Neural networks consist of input, hidden, and output layers.",
        filename="nn.pdf",
        page_number=1,
        chunk_index=0,
    )
    retrieved = [rag.RetrievedChunk(chunk=chunk, similarity=0.45)]
    mock_client = _mock_groq_client("Not found in your notes.")

    answer = rag.generate_answer(
        question="Who invented the transformer architecture?",
        retrieved_chunks=retrieved,
        api_key="gsk_test_key",
        client=mock_client,
    )

    assert answer.found is False
    assert answer.answer == rag.NOT_FOUND_MESSAGE
    assert answer.sources == []


def test_empty_invalid_and_scanned_pdfs():
    """Scenario 5: Gracefully handle 0-byte, corrupted, and blank/scanned PDFs."""
    result = rag.process_pdfs(
        [
            ("empty.pdf", b""),
            ("corrupted.pdf", b"not a real pdf at all"),
            ("scanned.pdf", make_blank_pdf_bytes()),
        ]
    )

    assert result.processed_files == []
    assert result.chunks == []
    assert len(result.skipped_files) == 3
    reasons = {name: msg for name, msg in result.skipped_files}
    assert "empty" in reasons["empty.pdf"].lower()
    assert "valid pdf" in reasons["corrupted.pdf"].lower()
    assert "no extractable text" in reasons["scanned.pdf"].lower()


def test_missing_api_key_raises_friendly_error(monkeypatch):
    """Scenario 7: Missing or placeholder GROQ_API_KEY raises MissingAPIKeyError."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("rag.load_dotenv"):
        with pytest.raises(rag.MissingAPIKeyError):
            rag.get_groq_api_key(streamlit_secrets={})

    monkeypatch.setenv("GROQ_API_KEY", "your_groq_api_key_here")
    with patch("rag.load_dotenv"):
        with pytest.raises(rag.MissingAPIKeyError):
            rag.get_groq_api_key(streamlit_secrets={})


def test_streamlit_secrets_fallback(monkeypatch):
    """Scenario 7: Supports st.secrets['GROQ_API_KEY'] when .env is absent."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("rag.load_dotenv"):
        key = rag.get_groq_api_key(streamlit_secrets={"GROQ_API_KEY": "gsk_from_secrets"})
    assert key == "gsk_from_secrets"


def test_prompt_enforces_strict_grounding():
    """Scenario 8: Prompt instructs LLM to use only supplied excerpts."""
    chunk = rag.TextChunk(
        text="ACID stands for Atomicity, Consistency, Isolation, Durability.",
        filename="db.pdf",
        page_number=4,
        chunk_index=0,
    )
    messages = rag.build_rag_prompt(
        "What does ACID stand for?",
        [rag.RetrievedChunk(chunk=chunk, similarity=0.82)],
    )
    assert len(messages) == 2
    assert "ONLY the provided note excerpts" in messages[0]["content"]
    assert rag.NOT_FOUND_MESSAGE in messages[0]["content"]
    assert "File: db.pdf | Page: 4" in messages[1]["content"]


# ---------------------------------------------------------------------------
# Streamlit AppTest UI tests
# ---------------------------------------------------------------------------


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_empty_question_warning():
    """Scenario 6: Submitting an empty question shows a friendly warning without crashing."""
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception

    at.button(key="ask_question_btn").click().run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert "enter a question" in at.warning[0].value.lower()


def test_app_missing_api_key_error(monkeypatch):
    """Scenario 7 (UI): Asking a question without GROQ_API_KEY shows a friendly error."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    # Seed processed notes in session state so we reach the API key check.
    at.session_state["chunks"] = [
        rag.TextChunk(
            text="TCP provides reliable, ordered delivery of bytes.",
            filename="networks.pdf",
            page_number=3,
            chunk_index=0,
        )
    ]
    at.session_state["chunk_embeddings"] = np.ones((1, 384), dtype=np.float32)

    with patch("rag.load_dotenv"):
        at.text_input(key="question_input").set_value("What does TCP provide?")
        at.button(key="ask_question_btn").click().run()

    assert not at.exception
    assert len(at.error) >= 1
    assert "GROQ_API_KEY" in at.error[0].value


def test_app_end_to_end_upload_ask_and_clear(monkeypatch):
    """Scenarios 1, 3, 4 (UI): Upload PDF, ask question, inspect answer & sources, then clear."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_key")
    pdf_bytes = make_pdf_bytes(
        [
            "Page one covers operating system processes and threads.",
            "Page two explains virtual memory and paging tables.",
        ]
    )

    mock_client = _mock_groq_client("Page two explains virtual memory and paging tables.")

    with patch("rag.OpenAI", return_value=mock_client):
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        assert not at.exception

        at.file_uploader[0].upload("os_notes.pdf", pdf_bytes)
        at.button(key="process_notes_btn").click().run()
        assert not at.exception
        assert len(at.success) >= 1
        assert "2 page(s)" in at.success[0].value

        at.text_input(key="question_input").set_value("What does page two explain?")
        at.button(key="ask_question_btn").click().run()
        assert not at.exception

        # Verify answer and source expander are rendered
        markdown_texts = "\n".join(m.value for m in at.markdown)
        assert "virtual memory" in markdown_texts.lower()
        assert len(at.expander) >= 1
        assert "os_notes.pdf" in at.expander[0].label
        assert "Page 2" in at.expander[0].label

        # Clear session
        at.button(key="clear_session_btn").click().run()
        assert not at.exception
        assert at.session_state["chunks"] == []
