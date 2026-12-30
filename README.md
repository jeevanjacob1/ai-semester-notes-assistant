# AI Semester Notes Assistant (Ask Your Notes – RAG)

> **Upload your notes. Ask anything. Learn smarter.**

An academic, beginner-friendly Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, **Sentence Transformers**, **PyPDF**, and the **Groq API**. Students can upload one or more semester PDF notes, ask questions in plain English, and receive answers generated **strictly** from their uploaded notes—complete with exact PDF filenames, page numbers, and source passages.

---

## Problem Statement

During exam preparation and coursework review, students often have dozens of lecture slides and semester PDFs. Searching across multiple PDFs with Ctrl+F misses paraphrased concepts, while general AI chatbots can hallucinate or mix in outside information that doesn't match the course syllabus.

**AI Semester Notes Assistant** solves this by grounding every answer exclusively in the student's uploaded PDFs and refusing to guess when the answer is not in the notes.

---

## Features

- **Multi-PDF Upload & Extraction:** Upload one or multiple semester PDFs at once using `pypdf`, preserving original filenames and 1-indexed page numbers.
- **Semantic Search (Real Embeddings):** Splits pages into overlapping chunks and encodes them using `sentence-transformers` (`all-MiniLM-L6-v2`) with NumPy cosine similarity retrieval.
- **Strictly Grounded Answers:** Sends only the top matching excerpts to the Groq LLM (`openai/gpt-oss-120b`) with strict instructions to answer solely from the supplied context.
- **Reliable Out-of-Scope Handling (Stretch Goal):** Uses a cosine similarity threshold (`0.25`) plus LLM grounding checks. If the notes do not support an answer, it returns:
  > `Not found in your notes.`
- **Inspectable Source Citations:** Displays expandable source cards showing the source PDF filename, original page number, cosine similarity score, and exact retrieved passage.
- **Graceful Error Handling:** Handles missing API keys, empty/corrupted/scanned PDFs, empty questions, and Groq API errors with clear user-facing messages.
- **Session Reset:** Clear uploaded notes and start a fresh session anytime from the sidebar.

---

## Technology Stack

| Component | Technology |
|---|---|
| Frontend / Web UI | Streamlit |
| PDF Text Extraction | PyPDF (`pypdf`) |
| Semantic Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Similarity | NumPy (cosine similarity) |
| LLM Inference | Groq API (`openai/gpt-oss-120b`) via `openai` Python SDK |
| Environment Config | `python-dotenv` (local `.env`) & `st.secrets` (Streamlit Cloud) |
| Testing | `pytest` & `streamlit.testing.v1.AppTest` |

---

## How RAG Works in This Application

1. **Extract & Chunk:** `pypdf.PdfReader` reads each uploaded PDF page by page, keeping `(filename, page_number)`. Each page is split into overlapping ~800-character chunks (150-character overlap) at sentence/word boundaries.
2. **Embed:** `all-MiniLM-L6-v2` converts every chunk into a 384-dimensional L2-normalized semantic vector stored in memory as a NumPy array.
3. **Retrieve:** When you ask a question, the question is embedded with the same model and compared against all chunk vectors using cosine similarity. The top 4 chunks above the `0.25` similarity threshold are selected.
4. **Generate:** If no chunks pass the threshold, the app immediately returns `"Not found in your notes."` without calling the LLM. Otherwise, only those retrieved passages are sent to the Groq LLM with strict instructions not to use outside knowledge.

---

## Application Workflow

1. **Upload PDFs:** Select one or more text-based semester PDFs.
2. **Process Notes:** Click **Process notes** to extract pages, chunk text, and compute semantic embeddings.
3. **Ask a Question:** Type your question and click **Ask question**.
4. **Review Answer & Sources:** Read the grounded answer and expand the **Sources** section to verify the filename, page number, and exact text excerpt.
5. **New Session:** Click **Clear notes & start new session** in the sidebar to reset.

---

## Project Structure

```text
ai-semester-notes-assistant/
├── .streamlit/
│   └── config.toml        # Clean dual light/dark academic theme
├── tests/
│   └── test_rag.py        # Unit & Streamlit AppTest integration tests
├── app.py                 # Streamlit web interface
├── rag.py                 # PDF extraction, chunking, embeddings, retrieval & Groq LLM
├── requirements.txt       # Python dependencies
├── .env.example           # Example environment file for GROQ_API_KEY
├── .gitignore             # Excludes .env, .venv, secrets, and caches
└── README.md              # Project documentation
```

---

## Installation Instructions

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ai-semester-notes-assistant
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## API Key Configuration

This project uses the **Groq API** (`GROQ_API_KEY`). You can get a free API key from the [Groq Console](https://console.groq.com/keys).

### Option A: Local Development (`.env`)

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and add your key:
   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key
   ```

> **Security Note:** `.env` is listed in `.gitignore` and will never be committed to GitHub.

### Option B: Streamlit Community Cloud Deployment

1. Push your repository to GitHub (ensure `.env` is **not** committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set the main file path to `app.py`.
4. Open **Advanced settings → Secrets** and add:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key"
   ```
5. Click **Deploy**.

---

## How to Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

### Running Tests

```bash
pytest
```

---

## Example Questions

Assuming you uploaded Computer Science / Machine Learning / Database lecture notes:

- *"What is the difference between Breadth-First Search and Depth-First Search?"*
- *"Explain normalization in relational databases and what 3NF means."*
- *"How does backpropagation update neural network weights?"*
- *"What is the capital of Mars?"* *(Out-of-scope test — should return `"Not found in your notes."`)*

---

## Limitations

- **Text-Based PDFs Only:** Scanned PDFs that contain only images (no OCR text layer) cannot be read by `pypdf` and will be flagged as having no extractable text.
- **Session Memory:** Embeddings are stored in Streamlit session memory and are cleared when you refresh the browser or start a new session.
- **Rate Limits:** Free-tier Groq API keys have requests-per-minute and tokens-per-minute limits.
- **Chunk Boundaries:** Very long tables or formulas spanning multiple pages may lose formatting during plain-text extraction.
