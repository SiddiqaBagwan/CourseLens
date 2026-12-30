# CourseLens


**A PDF-based study assistant powered by Retrieval-Augmented Generation (RAG).**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://courselens.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-66%20passed-2EA043)](#testing)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash--Lite-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)


**Live App:** [https://courselens.streamlit.app](https://courselens.streamlit.app)

Long course PDFs make it hard to quickly find definitions, compare concepts, or locate relevant exam questions—and general chatbots often answer from outside the syllabus without citing where a fact came from. CourseLens indexes your uploaded lecture notes or textbooks and answers questions strictly from the retrieved passages, complete with inline page citations and expandable source excerpts.

---

## Features

- **PDF upload and full-document indexing:** Extracts text page by page with PyMuPDF, chunks by section headings (with paragraph/sentence/word fallback for oversized sections), and persists embeddings in ChromaDB with deterministic IDs to avoid duplicates.
- **Hybrid dense + BM25 retrieval:** Combines semantic vector search (`all-MiniLM-L6-v2`) with lexical BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Cross-encoder reranking:** Re-scores the fused top-`candidate_k` passages using `cross-encoder/ms-marco-MiniLM-L-6-v2` and applies intent-aware question-bank filtering (pure question-bank tables are excluded for explanation queries, while kept for practice-question and ambiguous queries).
- **Gemini-generated answers with page citations:** Uses the Google GenAI SDK (`google-genai`) with `gemini-3.5-flash-lite` by default to answer only from supplied context and cite supporting pages inline (e.g., `[p. 35]` or `[pp. 35–36]`).
- **Expandable source excerpts:** Displays the supporting excerpts and page ranges behind each answer inside expandable cards in the UI.
- **Insufficient-context responses & citation verification:** Explicitly states when the indexed PDF does not contain enough information, and runs a lightweight citation-integrity check (`check_answer_evidence`) to flag missing or unsupplied citations.
- **Session-isolated uploads and chat history:** Each browser session stores its own uploaded PDFs, ChromaDB indexes, and per-course conversation history under `data/courses/sessions/<session_id>/`.
- **Streamlit UI and CLI:** Use the web study assistant locally or on Streamlit Community Cloud, or query local indexes from the command line.

---

## How It Works

```mermaid
flowchart TD
    A["PDF Upload / Local PDF"] --> B["PyMuPDF Page Extraction<br/>(source, 1-based page numbers)"]
    B --> C["Heading-Based Chunking<br/>(with length-limit splitting)"]
    C --> D["Sentence Transformers Embeddings<br/>(all-MiniLM-L6-v2, 384-d)"]
    D --> E["Persistent ChromaDB Index"]

    Q["User Question"] --> F["Dense Vector Search<br/>(ChromaDB)"]
    Q --> G["BM25 Keyword Search<br/>(in-memory over ChromaDB text)"]
    E --> F
    E --> G

    F --> H["Reciprocal Rank Fusion<br/>(deduplicated by chunk_id, k=60)"]
    G --> H
    H --> I["Cross-Encoder Reranking<br/>(ms-marco-MiniLM-L-6-v2)"]
    I --> J["Intent-Aware Filtering<br/>(exclude pure Q-bank for explanation queries)"]
    J --> K["LangChain Prompt Template +<br/>Gemini Generation (google-genai)"]
    K --> L["Citation Integrity Check<br/>(check_answer_evidence)"]
    L --> M["Answer + Inline Page Citations +<br/>Expandable Source Excerpts"]
```

### Pipeline Stages

1. **Extraction & Chunking:** `extract_pdf_pages` reads every page of a PDF (preserving blank pages and 1-based page numbers). `chunk_pages_by_topic` groups text by numbered section headings (e.g., `2.1`, `3.1.2`) across page boundaries and splits oversized sections at paragraph, sentence, or word boundaries while tracking exact `start_page` and `end_page` spans.
2. **Embedding & Indexing:** `index_chunks` embeds chunks in batches with `all-MiniLM-L6-v2` and upserts them into ChromaDB using deterministic SHA-256 chunk IDs so re-indexing does not create duplicates.
3. **Why Hybrid Retrieval?** Dense vector search handles paraphrasing and conceptual similarity (e.g., *"how does linear search work"* matching related concepts), while BM25 excels at exact terminology, formulas, and identifiers (e.g., `L1/L2`, section labels, algorithm names). Combining both ranked lists via Reciprocal Rank Fusion (`1 / (60 + rank)`) captures strong candidates from either retriever without comparing incompatible raw score scales.
4. **Reranking & Intent-Aware Filtering:** `retrieve_reranked` scores each `(query, chunk)` pair with `cross-encoder/ms-marco-MiniLM-L-6-v2`. When a query is clearly an explanation request, pure question-bank tables are excluded so exam prompts do not outrank explanatory sections; practice-question and ambiguous queries keep them searchable.
5. **Generation & Citation Verification:** `generate_grounded_answer` formats the top chunks with `[N]` and `[p. X]` / `[pp. X–Y]` headers using `langchain-core`'s `ChatPromptTemplate`, instructs Gemini to treat retrieved text as untrusted evidence (never instructions), and runs `check_answer_evidence` to verify citation integrity. A passing check confirms valid inline citations (or an explicit insufficient-context abstention), not full semantic entailment of every claim.

---

## Tech Stack

| Library / Tool | Role in CourseLens |
|---|---|
| `pymupdf` | Page-by-page PDF text extraction and local error handling (missing, corrupt, password-protected PDFs) |
| `sentence-transformers` | Dense embeddings (`all-MiniLM-L6-v2`) and cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| `chromadb` | Persistent local vector storage for chunks, embeddings, and metadata |
| `rank-bm25` | In-memory BM25 keyword retrieval over stored ChromaDB chunk text |
| `langchain-core` | Prompt formatting only (`ChatPromptTemplate` for system/human messages) |
| `google-genai` | Live Gemini API calls via a minimal `_GeminiChatAdapter` (default: `gemini-3.5-flash-lite`) |
| `streamlit` | Web UI, course library sidebar, upload progress bar, chat interface, and session state |
| `python-dotenv` | Loads `GEMINI_API_KEY` and optional overrides from a local `.env` file |
| `fastapi`, `uvicorn`, `httpx`, `pytest` | Dev/optional API endpoints (`/health`, `/ask`) and unit test suite (`requirements-dev.txt`) |

> **Note:** CourseLens uses `langchain-core` solely for `ChatPromptTemplate` message formatting—it does **not** currently use full LangChain chains, agents, or provider integrations.

---

## Getting Started

### Prerequisites

- Python **3.11+** (verified locally on Python 3.13.5)
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone and Install

```bash
git clone https://github.com/SiddiqaBagwan/Courselens.git
cd Courselens
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

Install runtime dependencies (or use `requirements-dev.txt` to include FastAPI and `pytest`):

```bash
pip install -r requirements.txt
```

### 2. Configure Local `.env`

Create a `.env` file in the repository root (already listed in `.gitignore`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional override (defaults to gemini-3.5-flash-lite)
# COURSELENS_GEMINI_MODEL=gemini-3.5-flash-lite
# Optional: set to true to require locally cached Hugging Face models
# COURSELENS_LOCAL_MODELS_ONLY=false
```

Never commit `.env` or share your API key.

### 3. Run the Streamlit App

```bash
streamlit run streamlit_app.py
```

`streamlit_app.py` puts `src/` on `sys.path` automatically, so no `PYTHONPATH` configuration is required.

### 4. Run the CLI

When querying local pre-indexed courses (`ds` at `data/chroma`, `oop` at `data/chroma_oop`):

- **Windows (PowerShell):**
  ```powershell
  $env:PYTHONPATH = "src"
  # One-shot question
  python -m courselens.cli --course ds --query "What is a circular queue and what are its main operations?"
  # Interactive mode
  python -m courselens.cli --course oop
  ```
- **macOS / Linux:**
  ```bash
  export PYTHONPATH=src
  python -m courselens.cli --course ds --query "What is a circular queue and what are its main operations?"
  python -m courselens.cli --course oop
  ```

### First-Run Model Downloads & Offline Mode

On the first indexing or retrieval run, `sentence-transformers` downloads `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face and caches them locally. Once cached, you can force offline loading by setting:

```env
COURSELENS_LOCAL_MODELS_ONLY=true
```

---

## Using the App

1. Open the sidebar and enter a **Course name** under **Add a Course**.
2. Upload a text-based course **PDF** and click **Add Course**.
3. Wait while CourseLens shows real batch-indexing progress. When finished, you will see **"Your course is ready. Ask a question."** (If indexing fails, a helpful message and **Retry** button appear.)
4. Type a question in the chat box and click **Ask**.
5. Read the grounded answer with inline page citations and expand **Sources** beneath the answer to inspect supporting excerpts and page numbers.

### Example Cited Answer

> A **Circular Queue** is a way of implementing a normal queue where the last element of the queue is connected to the first element, forming a circle [p. 104]. Operations follow the FIFO (First In First Out) principle, and it is also referred to as a Ring Buffer [p. 104].
>
> Main operations:
> 1. **getFront**: Retrieve the front item [pp. 104–105].
> 2. **getRear**: Retrieve the last item [pp. 104–105].
> 3. **enqueue(value)**: Insert an element at the rear [pp. 104–105].
> 4. **dequeue()**: Delete an element from the front [pp. 104–105].

> **Cloud Demo Storage Note:** On the hosted demo (`https://courselens.streamlit.app`), the course library starts empty because private course PDFs and local indexes are not committed to Git. Uploaded PDFs, indexes, and chat history are isolated per browser session and are **ephemeral**—they are not permanently stored and reset when a container restarts or a new session begins.

---

## Project Structure

```text
Courselens/
├── streamlit_app.py                  # Root-level Streamlit Cloud entry point
├── requirements.txt                  # Runtime dependencies for the Streamlit app
├── requirements-dev.txt              # Runtime + API and testing dependencies
├── .gitignore                        # Excludes .env, data/, indexes, caches
├── eval/
│   └── retrieval_eval.json           # Evaluation query dataset
├── src/courselens/
│   ├── cli.py                        # One-shot and interactive CLI
│   ├── ingestion/
│   │   ├── pdf_extractor.py          # PyMuPDF page-level extraction
│   │   ├── chunker.py                # Heading-based + length-limit chunking
│   │   └── indexer.py                # Batched embeddings & ChromaDB upsert
│   ├── retrieval/
│   │   ├── dense.py                  # ChromaDB vector search
│   │   ├── bm25.py                   # In-memory BM25 search over ChromaDB
│   │   ├── rrf.py                    # Reciprocal Rank Fusion
│   │   ├── filtering.py              # Intent-aware question-bank filtering
│   │   ├── rerank.py                 # Cross-encoder reranking
│   │   └── eval.py                   # Hit@K, Recall@K, MRR@K harness
│   ├── generation/
│   │   ├── answer.py                 # Prompt formatting, Gemini adapter & RAG flow
│   │   └── evidence.py               # Citation-integrity checker
│   ├── api/
│   │   └── app.py                    # FastAPI service (/health, /ask)
│   └── ui/
│       ├── app.py                    # Streamlit interface
│       └── service.py                # Session-scoped storage & indexing helpers
└── tests/                            # Unit & regression test suite (12 modules)
```

---

## Testing

Install development dependencies (includes `pytest`, `fastapi`, `uvicorn`, and `httpx`):

```bash
pip install -r requirements-dev.txt
```

Run the full test suite:

- **Windows (PowerShell):**
  ```powershell
  $env:PYTHONPATH = "src"
  python -m pytest -v
  ```
- **macOS / Linux:**
  ```bash
  PYTHONPATH=src python -m pytest -v
  ```

Latest verified result: **66 passed, 1 warning** (all 12 test modules passing; no live LLM calls or model downloads required during unit tests).

---

## Deployment and Configuration

### Streamlit Community Cloud

1. Push the repository to GitHub (ensure `.env` and `data/` remain ignored).
2. In Streamlit Community Cloud, create a new app pointing to:
   - **Main file path:** `streamlit_app.py`
3. Open **App settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
   *(Optional: `COURSELENS_GEMINI_MODEL = "gemini-3.5-flash-lite"`)*

### Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes (for live answers) | — | Google Gemini API key (also checks `GOOGLE_API_KEY`) |
| `COURSELENS_GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Override the Gemini model used for generation |
| `COURSELENS_LOCAL_MODELS_ONLY` | No | `false` | Set to `true` to load cached Hugging Face models offline only |

### Cloud Behavior Notes

- **Ephemeral storage:** Uploaded PDFs and ChromaDB indexes live inside each visitor's session directory under `data/courses/sessions/<session_id>/` and do not persist across container restarts.
- **Cold-start latency:** On a fresh container, downloading `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` can make the first indexing or question request noticeably slower.

---

## Limitations and Roadmap

### Current Limitations

- **Scanned / image-only PDFs:** Only embedded text is extracted via PyMuPDF; OCR is not supported.
- **Citation check scope:** `check_answer_evidence` verifies citation integrity (valid labels pointing to non-empty supplied chunks, or explicit insufficient-context abstentions), not whether every individual claim is semantically entailed by the cited text.
- **In-memory BM25 cache:** Cached per collection in memory; callers must clear or rebuild the cache after modifying ChromaDB externally.
- **No persistent cloud storage:** Cloud uploads are session-scoped and ephemeral.
- **No automatic answer-time abstention threshold on retrieval scores:** Retrieval always returns top-`k` candidates for non-empty indexes; abstention relies on the Gemini prompt and evidence check.

### Planned Features

- OCR support for scanned lecture notes and slide decks
- Persistent user-managed course storage for cloud deployments
- Deeper claim-level faithfulness verification
- Expanded multi-course evaluation datasets
- Optional full LangChain integration if multi-step orchestration or additional LLM providers are added

---

## Author

Built by **Siddiqa Bagwan** — [@SiddiqaBagwan](https://github.com/SiddiqaBagwan)
