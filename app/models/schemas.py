"""
Pydantic schemas for API request/response validation.

Pydantic schemas (similar to DTOs in Spring Boot) define the shape of
data coming into and going out of the API. FastAPI uses these for
automatic validation, serialization, and OpenAPI documentation.
"""

from datetime import datetime

from pydantic import BaseModel, Field


# ==================== Document Schemas ====================


class DocumentResponse(BaseModel):
    """Response schema for a single document."""

    id: int
    filename: str
    file_type: str
    file_size: int
    chunk_count: int
    upload_date: datetime
    status: str

    model_config = {"from_attributes": True}  # Allows creating from SQLAlchemy model


class DocumentListResponse(BaseModel):
    """Response schema for listing all documents."""

    documents: list[DocumentResponse]
    total: int


# ==================== Chat Schemas ====================


class ChatRequest(BaseModel):
    """Request schema for asking a question about a document."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The question to ask about the document",
    )
    document_id: int = Field(
        ...,
        description="ID of the document to query",
    )
    model_provider: str = Field(
        default="ollama",
        description="LLM provider to use: 'ollama' (free) or 'openai' (paid)",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant chunks to retrieve",
    )


class SourceChunk(BaseModel):
    """A single source chunk used to generate the answer."""

    chunk_index: int
    text: str
    relevance_score: float


class ChatResponse(BaseModel):
    """Response schema for a chat answer."""

    answer: str
    sources: list[SourceChunk]
    model_used: str
    response_time: float = Field(description="Response time in seconds")
    document_id: int


class ChatHistoryItem(BaseModel):
    """Single item in chat history."""

    id: int
    question: str
    answer: str
    model_used: str
    response_time: float
    timestamp: datetime

    model_config = {"from_attributes": True}


class ChatHistoryResponse(BaseModel):
    """Response schema for chat history."""

    messages: list[ChatHistoryItem]
    total: int
    document_id: int


# ==================== Health Schemas ====================


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""

    status: str = "healthy"
    version: str
    database: str = "connected"
    vector_store: str = "connected"
    ollama: str = "unknown"
    embedding_model: str = "loaded"


# ==================== Error Schemas ====================


class ErrorResponse(BaseModel):
    """Standard error response schema."""

    detail: str
    error_code: str | None = None
