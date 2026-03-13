"""
FastAPI application entry point.

This is where the FastAPI app is created and configured.
Similar to Spring Boot's @SpringBootApplication main class.

The app uses a "lifespan" context manager for startup/shutdown events:
- Startup: Initialize database, create upload directory
- Shutdown: Clean up resources

Run with: uvicorn app.main:app --reload
Or: make run
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.models.database import init_db

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan events.

    Code before 'yield' runs on startup.
    Code after 'yield' runs on shutdown.

    Similar to @PostConstruct / @PreDestroy in Spring Boot.
    """
    # === STARTUP ===
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")

    # Initialize database tables
    init_db()
    logger.info("Database initialized")

    # Create upload directory
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Upload directory: {settings.upload_path}")

    # Pre-load embedding model (so first request isn't slow)
    try:
        from app.services.embedding_service import EmbeddingService

        EmbeddingService()
        logger.info("Embedding model pre-loaded")
    except Exception as e:
        logger.warning(f"Could not pre-load embedding model: {e}")

    logger.info(f"Application ready! Docs at http://localhost:{settings.port}/docs")

    yield  # App is running

    # === SHUTDOWN ===
    logger.info("Shutting down...")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI-powered Document Q&A System using RAG (Retrieval-Augmented Generation). "
        "Upload documents (PDF, DOCX, TXT) and ask questions - the AI will answer "
        "based on document content using semantic search and LLMs."
    ),
    lifespan=lifespan,
)

# CORS middleware - allows frontend (Streamlit) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
from app.api.routes import chat, documents, health  # noqa: E402

app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(health.router)


@app.get("/", tags=["Root"])
def root():
    """Root endpoint - redirects to API documentation."""
    return {
        "message": f"Welcome to {settings.app_name}",
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }
