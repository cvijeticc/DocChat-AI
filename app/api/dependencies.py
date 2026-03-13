"""
FastAPI dependency injection.

Dependencies in FastAPI work like Spring Boot's @Autowired:
they automatically provide instances of services to route handlers.

Instead of creating service instances manually in every route,
we define them here and FastAPI injects them automatically.

Usage in routes:
    @router.post("/chat")
    def chat(
        request: ChatRequest,
        db: Session = Depends(get_db),
        rag: RAGPipeline = Depends(get_rag_pipeline),
    ):
        result = rag.answer_question(...)
"""

import logging

from app.services.embedding_service import EmbeddingService
from app.services.rag_pipeline import RAGPipeline
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Singleton instances (created once, reused)
_embedding_service: EmbeddingService | None = None
_vector_store: VectorStore | None = None
_rag_pipeline: RAGPipeline | None = None


def get_embedding_service() -> EmbeddingService:
    """Get or create the embedding service singleton."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


def get_vector_store() -> VectorStore:
    """Get or create the vector store singleton."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store


def get_rag_pipeline() -> RAGPipeline:
    """Get or create the RAG pipeline singleton."""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline
