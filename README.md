# CourseLens

A Python-based Retrieval-Augmented Generation (RAG) project.

## Project Structure

```text
courselens/
├── src/
│   └── courselens/
│       ├── ingestion/    # Document loading and chunking
│       ├── retrieval/    # Indexing and similarity search
│       ├── generation/   # Prompting and LLM response generation
│       └── api/          # HTTP API endpoints
├── tests/                # Test suite
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

1. Create and activate a virtual environment:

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

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run tests:
   ```bash
   pytest
   ```
