# Enterprise RAG Assistant

A document question-answering backend that uses retrieval-augmented
generation to answer questions from uploaded PDF documents with
page-aware citations.

## Implemented Features

- PDF upload through FastAPI
- Page-by-page PDF text extraction
- Page-aware text chunking
- Text sanitization
- MiniLM embeddings
- PostgreSQL and pgvector storage
- Semantic similarity search
- Document-specific filtering
- Minimum similarity threshold
- Top-k retrieval
- Local answer generation with Ollama
- Inline source citations
- Structured source metadata and excerpts

## Architecture

```text
PDF Upload
    ↓
Page-aware Text Extraction
    ↓
Text Chunking
    ↓
MiniLM Embeddings
    ↓
PostgreSQL + pgvector
    ↓
Semantic Retrieval
    ↓
Prompt Construction
    ↓
Ollama
    ↓
Grounded Answer with Page Citations
```

## Tech Stack

- Python
- FastAPI
- SQLAlchemy
- PostgreSQL
- pgvector
- Supabase
- Sentence Transformers
- Ollama
- PyPDF
- HTTPX

## Project Structure

```text
enterprise-rag-assistant/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── db/
│   │   ├── models/
│   │   ├── services/
│   │   └── main.py
│   ├── .env.example
│   └── requirements.txt
├── frontend/
├── .gitignore
└── README.md
```

## Current API Endpoints

### Upload a PDF

```http
POST /documents/upload
```

### Retrieve relevant document chunks

```http
POST /api/query
```

### Generate a grounded answer

```http
POST /api/answer
```

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/enterprise-rag-assistant.git
cd enterprise-rag-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Configure environment variables

Copy:

```text
backend/.env.example
```

to:

```text
backend/.env
```

Then replace the example values with your local database and Ollama
configuration.

### 5. Start Ollama

Make sure Ollama is running and that the model configured in
`OLLAMA_MODEL` has been downloaded.

### 6. Run the backend

```bash
cd backend
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Example Query

```json
{
  "question": "What is Amazon S3?",
  "limit": 5,
  "document_id": 10,
  "minimum_similarity": 0.35
}
```

## Project Status

The core RAG backend is implemented. This is an interview portfolio
project and is not intended to be a production-ready system.