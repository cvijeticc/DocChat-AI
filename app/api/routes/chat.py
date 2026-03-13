"""
Chat API routes.

Endpoints for asking questions about documents and viewing chat history.

The main endpoint (POST /api/chat) triggers the full RAG pipeline:
1. User sends a question + document_id
2. RAG pipeline finds relevant chunks and generates an answer
3. The question, answer, and sources are saved to chat history
4. Response is returned to the client
"""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.dependencies import get_rag_pipeline
from app.models.database import ChatMessage, Document, get_db
from app.models.schemas import (
    ChatHistoryItem,
    ChatHistoryResponse,
    ChatRequest,
    ChatResponse,
    SourceChunk,
)
from app.services.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post(
    "",
    response_model=ChatResponse,
    summary="Ask a question about a document",
    description="Send a question and get an AI-generated answer based on document content.",
)
def ask_question(
    request: ChatRequest,
    db: Session = Depends(get_db),
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
):
    """
    Ask a question about an uploaded document.

    The RAG pipeline will:
    1. Find the most relevant parts of the document
    2. Use an LLM to generate an answer based on those parts
    3. Return the answer with source references
    """
    # Verify document exists and is ready
    doc = db.query(Document).filter(Document.id == request.document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    if doc.status != "ready":
        raise HTTPException(
            status_code=400,
            detail=f"Document is not ready for queries. Status: {doc.status}",
        )

    # Run RAG pipeline
    try:
        result = rag_pipeline.answer_question(
            question=request.question,
            document_id=request.document_id,
            model_provider=request.model_provider,
            top_k=request.top_k,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"RAG pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {e}")

    # Save to chat history
    chat_message = ChatMessage(
        document_id=request.document_id,
        question=request.question,
        answer=result["answer"],
        context_chunks=result["context_chunks"],
        model_used=result["model_used"],
        response_time=result["response_time"],
    )
    db.add(chat_message)
    db.commit()

    # Build response
    sources = [
        SourceChunk(
            chunk_index=s["chunk_index"],
            text=s["text"],
            relevance_score=s["relevance_score"],
        )
        for s in result["sources"]
    ]

    return ChatResponse(
        answer=result["answer"],
        sources=sources,
        model_used=result["model_used"],
        response_time=result["response_time"],
        document_id=request.document_id,
    )


@router.get(
    "/history/{document_id}",
    response_model=ChatHistoryResponse,
    summary="Get chat history for a document",
)
def get_chat_history(document_id: int, db: Session = Depends(get_db)):
    """
    Retrieve all previous questions and answers for a document.

    Returns messages in chronological order (oldest first).
    """
    # Verify document exists
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.document_id == document_id)
        .order_by(ChatMessage.timestamp.asc())
        .all()
    )

    return ChatHistoryResponse(
        messages=[ChatHistoryItem.model_validate(m) for m in messages],
        total=len(messages),
        document_id=document_id,
    )
