"""
Document management API routes.

Endpoints for uploading, listing, and deleting documents.
This is comparable to a Spring Boot @RestController.

Flow when a document is uploaded:
1. Receive file via multipart form upload
2. Save file to disk
3. Parse text content (PDF/DOCX/TXT)
4. Split text into chunks
5. Generate embeddings for each chunk
6. Store embeddings in ChromaDB
7. Save metadata to SQLite
8. Return document info to client
"""

import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.config import settings
from app.api.dependencies import get_embedding_service, get_vector_store
from app.models.database import Document, get_db
from app.models.schemas import DocumentListResponse, DocumentResponse
from app.services.chunking import RecursiveChunker
from app.services.document_processor import DocumentProcessor, DocumentProcessingError
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document",
    description="Upload a PDF, DOCX, or TXT file for Q&A processing.",
)
def upload_document(
    file: UploadFile,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
):
    """
    Upload and process a document for RAG-based Q&A.

    Steps:
    1. Validate file type and size
    2. Save to disk
    3. Extract text → chunk → embed → store vectors
    4. Save metadata to database
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Supported: .pdf, .docx, .txt",
        )

    # Save file to upload directory
    upload_path = settings.upload_path / file.filename
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        file_size = upload_path.stat().st_size
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Check file size
    max_size = settings.max_file_size_mb * 1024 * 1024
    if file_size > max_size:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum: {settings.max_file_size_mb}MB",
        )

    # Create database record (status: processing)
    doc = Document(
        filename=file.filename,
        file_type=file_ext.lstrip("."),
        file_size=file_size,
        status="processing",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    try:
        # Step 1: Extract text from document
        processor = DocumentProcessor()
        text = processor.process(upload_path)

        # Step 2: Chunk the text
        chunker = RecursiveChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        chunks = chunker.chunk_text(text, metadata={"document_id": doc.id})

        if not chunks:
            raise DocumentProcessingError("No text chunks could be created")

        # Step 3: Generate embeddings for all chunks
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = embedding_service.embed_texts(chunk_texts)

        # Step 4: Store in vector database
        vector_store.add_document(
            document_id=doc.id,
            chunks=chunks,
            embeddings=embeddings,
        )

        # Update document status
        doc.chunk_count = len(chunks)
        doc.status = "ready"
        db.commit()
        db.refresh(doc)

        logger.info(
            f"Document '{file.filename}' processed: "
            f"{len(chunks)} chunks, {len(text)} chars"
        )

    except (DocumentProcessingError, Exception) as e:
        # Mark document as error
        doc.status = "error"
        db.commit()
        logger.error(f"Failed to process document: {e}")
        raise HTTPException(status_code=500, detail=f"Document processing failed: {e}")

    return doc


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all documents",
)
def list_documents(db: Session = Depends(get_db)):
    """Get a list of all uploaded documents with their metadata."""
    documents = db.query(Document).order_by(Document.upload_date.desc()).all()
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in documents],
        total=len(documents),
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document details",
)
def get_document(document_id: int, db: Session = Depends(get_db)):
    """Get details for a specific document."""
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document",
)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    vector_store: VectorStore = Depends(get_vector_store),
):
    """
    Delete a document and all its associated data.

    Removes:
    - Vector embeddings from ChromaDB
    - Document record and chat history from SQLite
    - Uploaded file from disk
    """
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete vectors from ChromaDB
    vector_store.delete_document(document_id)

    # Delete uploaded file
    file_path = settings.upload_path / doc.filename
    if file_path.exists():
        file_path.unlink()

    # Delete from database (cascades to chat_messages)
    db.delete(doc)
    db.commit()

    logger.info(f"Deleted document {document_id}: {doc.filename}")
