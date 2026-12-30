"""
Streamlit web interface for AI Semester Notes Assistant (Ask Your Notes - RAG).
"""

from __future__ import annotations

import numpy as np
import streamlit as st

import rag

st.set_page_config(
    page_title="AI Semester Notes Assistant",
    page_icon=":material/school:",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def get_cached_embedding_model():
    """Load and cache the Sentence Transformer model across reruns."""
    return rag.load_embedding_model(rag.EMBEDDING_MODEL_NAME)


def _init_session_state() -> None:
    """Initialize all session-state keys in one place."""
    defaults = {
        "chunks": [],
        "chunk_embeddings": np.empty((0, 0), dtype=np.float32),
        "processed_files": [],
        "skipped_files": [],
        "total_pages": 0,
        "last_answer": None,
        "last_question": "",
        "uploader_key": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_session() -> None:
    """Reset uploaded notes, embeddings, and Q&A history for a new session."""
    st.session_state.chunks = []
    st.session_state.chunk_embeddings = np.empty((0, 0), dtype=np.float32)
    st.session_state.processed_files = []
    st.session_state.skipped_files = []
    st.session_state.total_pages = 0
    st.session_state.last_answer = None
    st.session_state.last_question = ""
    st.session_state.uploader_key += 1


def _handle_process_notes(uploaded_files) -> None:
    """Extract text, chunk pages, and build semantic embeddings for uploaded PDFs."""
    if not uploaded_files:
        st.warning("Please upload at least one PDF file before processing.", icon=":material/warning:")
        return

    file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]

    try:
        with st.spinner("Extracting text and generating semantic embeddings..."):
            process_result = rag.process_pdfs(file_payloads)

            st.session_state.skipped_files = process_result.skipped_files
            st.session_state.processed_files = process_result.processed_files
            st.session_state.total_pages = process_result.total_pages
            st.session_state.last_answer = None

            if not process_result.chunks:
                st.session_state.chunks = []
                st.session_state.chunk_embeddings = np.empty((0, 0), dtype=np.float32)
                st.error(
                    "No readable text could be extracted from the uploaded PDFs. "
                    "Please check that your files are valid, text-based PDFs.",
                    icon=":material/error:",
                )
                return

            model = get_cached_embedding_model()
            texts = [chunk.text for chunk in process_result.chunks]
            embeddings = rag.generate_embeddings(texts, model)

            st.session_state.chunks = process_result.chunks
            st.session_state.chunk_embeddings = embeddings

        st.success(
            f"Processed {len(process_result.processed_files)} PDF(s): "
            f"{process_result.total_pages} page(s) and {len(process_result.chunks)} chunk(s) indexed.",
            icon=":material/check_circle:",
        )
    except rag.RAGError as exc:
        st.error(str(exc), icon=":material/error:")
    except Exception as exc:
        st.error(f"Unexpected error while processing notes: {exc}", icon=":material/error:")


def _handle_ask_question(question: str) -> None:
    """Retrieve relevant chunks and generate a strictly grounded answer."""
    cleaned_question = question.strip()
    if not cleaned_question:
        st.warning("Please enter a question before clicking Ask question.", icon=":material/warning:")
        return

    if not st.session_state.chunks or st.session_state.chunk_embeddings.size == 0:
        st.warning(
            "No processed notes found. Upload your PDFs and click Process notes first.",
            icon=":material/warning:",
        )
        return

    try:
        api_key = rag.get_groq_api_key(st.secrets)
        with st.spinner("Searching your notes and generating answer..."):
            model = get_cached_embedding_model()
            retrieved = rag.retrieve_relevant_chunks(
                question=cleaned_question,
                chunks=st.session_state.chunks,
                chunk_embeddings=st.session_state.chunk_embeddings,
                model=model,
            )
            result = rag.generate_answer(
                question=cleaned_question,
                retrieved_chunks=retrieved,
                api_key=api_key,
            )
        st.session_state.last_question = cleaned_question
        st.session_state.last_answer = result
    except rag.RAGError as exc:
        st.error(str(exc), icon=":material/error:")
    except Exception as exc:
        st.error(f"Unexpected error while answering your question: {exc}", icon=":material/error:")


def main() -> None:
    _init_session_state()

    # Header
    st.title("AI Semester Notes Assistant", icon=":material/school:")
    st.caption("Upload your notes. Ask anything. Learn smarter.")

    # Sidebar: session info & reset
    with st.sidebar:
        st.subheader("Session overview", icon=":material/analytics:")
        st.metric("PDFs indexed", len(st.session_state.processed_files))
        col_pages, col_chunks = st.columns(2)
        col_pages.metric("Pages", st.session_state.total_pages)
        col_chunks.metric("Chunks", len(st.session_state.chunks))

        if st.session_state.processed_files:
            st.caption("Loaded files:")
            for fname in st.session_state.processed_files:
                st.markdown(f"- `{fname}`")

        st.space("small")
        st.button(
            "Clear notes & start new session",
            icon=":material/refresh:",
            on_click=_clear_session,
            width="stretch",
            key="clear_session_btn",
        )

        st.space("small")
        st.caption(
            f"Embeddings: `{rag.EMBEDDING_MODEL_NAME}`  \n"
            f"LLM: `{rag.GROQ_MODEL}` (Groq)"
        )

    # Step 1: Upload & process PDFs
    with st.container(border=True):
        st.subheader("1. Upload semester PDF notes", icon=":material/upload_file:")
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help="Text-based PDFs work best. Scanned image-only PDFs without OCR have no extractable text.",
        )

        col_process, col_status = st.columns([1, 2], vertical_alignment="center")
        with col_process:
            process_clicked = st.button(
                "Process notes",
                type="primary",
                icon=":material/auto_stories:",
                width="stretch",
                key="process_notes_btn",
            )
        with col_status:
            if st.session_state.chunks:
                st.caption(
                    f":green-badge[Ready] {len(st.session_state.processed_files)} file(s), "
                    f"{st.session_state.total_pages} page(s), {len(st.session_state.chunks)} chunk(s) indexed."
                )
            else:
                st.caption("Upload PDFs and click **Process notes** to index them.")

        if process_clicked:
            _handle_process_notes(uploaded_files)

        if st.session_state.skipped_files:
            for skipped_name, reason in st.session_state.skipped_files:
                st.warning(f"Skipped `{skipped_name}`: {reason}", icon=":material/warning:")

    # Step 2: Ask questions
    with st.container(border=True):
        st.subheader("2. Ask a question", icon=":material/chat:")
        question = st.text_input(
            "Question about your notes",
            placeholder="e.g., What are the main differences between BFS and DFS?",
            key="question_input",
        )
        ask_clicked = st.button(
            "Ask question",
            type="primary",
            icon=":material/search:",
            width="content",
            key="ask_question_btn",
        )

        if ask_clicked:
            _handle_ask_question(question)

    # Step 3: Answer & sources
    answer_result: rag.AnswerResult | None = st.session_state.last_answer
    if answer_result is not None:
        with st.container(border=True):
            st.subheader("Answer", icon=":material/smart_toy:")
            if st.session_state.last_question:
                st.caption(f"Question: {st.session_state.last_question}")

            if answer_result.found:
                st.markdown(answer_result.answer)
                st.subheader("Sources", icon=":material/menu_book:")
                st.caption("Inspect the exact note passages used to generate this answer.")
                for idx, retrieved in enumerate(answer_result.sources, start=1):
                    chunk = retrieved.chunk
                    label = (
                        f"Source {idx}: {chunk.filename} — Page {chunk.page_number} "
                        f"(similarity: {retrieved.similarity:.2f})"
                    )
                    with st.expander(label, icon=":material/description:"):
                        st.markdown(
                            f"**File:** `{chunk.filename}` | "
                            f"**Page:** `{chunk.page_number}` | "
                            f"**Cosine similarity:** `{retrieved.similarity:.3f}`"
                        )
                        st.text(chunk.text)
            else:
                st.warning(answer_result.answer, icon=":material/search_off:")


if __name__ == "__main__":
    main()
