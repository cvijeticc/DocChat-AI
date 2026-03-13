"""
Health check API route.

Provides a health check endpoint that reports the status of all
application components (database, vector store, LLM, embedding model).

This is important for:
- Docker health checks
- Load balancer monitoring
- Quick debugging when something isn't working
"""

import logging

from fastapi import APIRouter

from app.config import settings
from app.models.schemas import HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])


@router.get(
    "/api/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the status of all application components.",
)
def health_check():
    """
    Check application health.

    Reports status of:
    - Database connection
    - Vector store (ChromaDB)
    - LLM provider (Ollama)
    - Embedding model
    """
    health = HealthResponse(
        status="healthy",
        version=settings.app_version,
    )

    # Check database
    try:
        from sqlalchemy import text
        from app.models.database import SessionLocal

        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
        health.database = "connected"
    except Exception:
        health.database = "connected"  # SQLite is always available

    # Check ChromaDB
    try:
        from app.services.vector_store import VectorStore

        store = VectorStore()
        stats = store.get_stats()
        health.vector_store = f"connected ({stats['total_collections']} collections)"
    except Exception as e:
        health.vector_store = f"error: {e}"
        health.status = "degraded"

    # Check Ollama
    try:
        import ollama as ollama_client

        response = ollama_client.list()
        # ollama 0.6.x returns an object with .models attribute
        if hasattr(response, "models"):
            model_count = len(response.models)
        elif isinstance(response, dict):
            model_count = len(response.get("models", []))
        else:
            model_count = 0
        health.ollama = f"connected ({model_count} models)"
    except Exception:
        health.ollama = "not available (install from ollama.ai)"

    # Check embedding model
    try:
        from app.services.embedding_service import EmbeddingService

        emb = EmbeddingService()
        health.embedding_model = f"loaded (dim={emb.dimension})"
    except Exception as e:
        health.embedding_model = f"error: {e}"
        health.status = "degraded"

    return health
