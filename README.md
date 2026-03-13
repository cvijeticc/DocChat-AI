# DocChat AI

An AI-powered document question-answering system built with **RAG (Retrieval-Augmented Generation)**. Upload documents (PDF, DOCX, TXT) and ask questions - the AI answers based on document content using semantic search and LLMs.

## Architecture

```
User Question
     |
     v
+------------+     +-----------+     +------------+
|   Embed    |---->|  Retrieve |---->|  Generate  |
|  Question  |     |  Chunks   |     |   Answer   |
+------------+     +-----------+     +------------+
(HuggingFace)       (ChromaDB)      (Ollama/OpenAI)
     |                  |                  |
     v                  v                  v
  384-dim           Top-K most         LLM produces
  vector            relevant           answer from
                    chunks             context
```

### How RAG Works

1. **Upload**: Document is parsed, split into chunks, and each chunk is converted to a vector (embedding)
2. **Store**: Vectors are stored in ChromaDB (vector database)
3. **Query**: User's question is converted to a vector
4. **Retrieve**: Most similar document chunks are found via cosine similarity
5. **Generate**: Retrieved chunks + question are sent to an LLM which generates the answer

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Backend | **FastAPI** | REST API framework |
| Database | **SQLite + SQLAlchemy** | Document metadata & chat history |
| Vector DB | **ChromaDB** | Semantic search with embeddings |
| Embeddings | **HuggingFace** (all-MiniLM-L6-v2) | Text to vector conversion (free, local) |
| LLM | **Ollama** (mistral) | Answer generation (free, local) |
| LLM (alt) | **OpenAI** (gpt-3.5-turbo) | Answer generation (paid, cloud) |
| Frontend | **Streamlit** | Web UI for demo |
| Testing | **pytest** | Unit & integration tests |
| CI/CD | **GitHub Actions** | Automated linting & testing |
| Container | **Docker** | Deployment |

## Features

- Upload and process PDF, DOCX, and TXT documents
- Semantic search using vector embeddings
- Multi-provider LLM support (Ollama free / OpenAI paid)
- Chat history per document
- Source chunk references with relevance scores
- RESTful API with auto-generated Swagger docs
- Streamlit web UI for interactive demo
- Docker Compose for one-command deployment
- Comprehensive test suite

## Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) (for free local LLM)

### 1. Clone and Install

```bash
git clone https://github.com/cvijeticc/DocChat-AI.git
cd DocChat-AI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings (OpenAI key is optional)
```

### 3. Install Ollama and Pull Model

```bash
# Install Ollama from https://ollama.ai
ollama pull mistral
```

### 4. Run the Application

```bash
# Terminal 1: Start FastAPI backend
make run
# or: uvicorn app.main:app --reload --port 8000

# Terminal 2: Start Streamlit frontend
make frontend
# or: streamlit run frontend/streamlit_app.py
```

### 5. Open in Browser

- **API Docs**: http://localhost:8000/docs
- **Frontend**: http://localhost:8501

### Docker (Alternative)

```bash
docker-compose -f docker/docker-compose.yml up --build

# Pull Ollama model (first time only):
docker exec -it doc-qa-ollama ollama pull mistral
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/documents/upload` | Upload a document |
| `GET` | `/api/documents` | List all documents |
| `GET` | `/api/documents/{id}` | Get document details |
| `DELETE` | `/api/documents/{id}` | Delete a document |
| `POST` | `/api/chat` | Ask a question |
| `GET` | `/api/chat/history/{doc_id}` | Get chat history |
| `GET` | `/api/health` | Health check |

## Project Structure

```
DocChat-AI/
├── app/
│   ├── main.py                    # FastAPI entry point
│   ├── config.py                  # Settings (pydantic-settings)
│   ├── models/
│   │   ├── database.py            # SQLAlchemy models
│   │   └── schemas.py             # Pydantic request/response schemas
│   ├── api/
│   │   ├── dependencies.py        # Dependency injection
│   │   └── routes/
│   │       ├── documents.py       # Document CRUD endpoints
│   │       ├── chat.py            # Q&A endpoints
│   │       └── health.py          # Health check
│   ├── services/
│   │   ├── document_processor.py  # PDF/DOCX/TXT parsing
│   │   ├── chunking.py            # Text chunking with overlap
│   │   ├── embedding_service.py   # HuggingFace embeddings
│   │   ├── vector_store.py        # ChromaDB operations
│   │   ├── llm_service.py         # LLM abstraction layer
│   │   └── rag_pipeline.py        # RAG orchestration
│   └── utils/
│       └── text_utils.py          # Text helper functions
├── frontend/
│   └── streamlit_app.py           # Streamlit web UI
├── tests/                         # pytest test suite
├── docker/                        # Docker configuration
├── .github/workflows/ci.yml       # GitHub Actions CI
└── README.md
```

## Running Tests

```bash
# Run all tests
make test

# Run with verbose output
pytest tests/ -v

# Run specific test file
pytest tests/test_chunking.py -v
```

## Key Design Decisions

1. **ChromaDB over Pinecone/Weaviate**: Embedded, no separate server needed, perfect for demos
2. **Ollama over OpenAI**: Free, local, no API key required for basic usage
3. **FastAPI over Flask/Django**: Async support, auto-docs, Pydantic validation
4. **SQLite over PostgreSQL**: Zero configuration, portable, sufficient for demo scale
5. **Sentence-transformers over OpenAI embeddings**: Free, local, good quality

## Future Improvements

- [ ] Streaming LLM responses (Server-Sent Events)
- [ ] Multi-document Q&A (search across all documents)
- [ ] User authentication with JWT
- [ ] Advanced chunking strategies (semantic chunking)
- [ ] Evaluation pipeline (RAGAS metrics)
- [ ] Support for more file formats (HTML, Markdown, CSV)
- [ ] Conversation memory (multi-turn chat with context)
- [ ] Model fine-tuning on domain-specific data

## License

MIT
