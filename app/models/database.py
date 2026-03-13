"""
SQLAlchemy database models and session management.

This module defines the database schema for storing document metadata
and chat history. Uses SQLite for simplicity and portability.
"""

from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""

    pass


class Document(Base):
    """
    Stores metadata about uploaded documents.

    Each document goes through: upload → parse → chunk → embed → store in vector DB.
    This table tracks the document's lifecycle and metadata.
    """

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(10), nullable=False)  # pdf, docx, txt
    file_size = Column(Integer, nullable=False)  # bytes
    chunk_count = Column(Integer, default=0)
    upload_date = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    status = Column(String(20), default="processing")  # processing, ready, error

    # Relationship: one document has many chat messages
    chat_messages = relationship("ChatMessage", back_populates="document", cascade="all, delete")

    def __repr__(self) -> str:
        return f"<Document(id={self.id}, filename='{self.filename}', status='{self.status}')>"


class ChatMessage(Base):
    """
    Stores chat history (questions and answers) for each document.

    Each message records the question asked, the AI-generated answer,
    which chunks were used as context, and which LLM model was used.
    """

    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    context_chunks = Column(Text, default="")  # JSON string of chunk indices used
    model_used = Column(String(50), default="ollama")
    response_time = Column(Float, default=0.0)  # seconds
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationship: each message belongs to one document
    document = relationship("Document", back_populates="chat_messages")

    def __repr__(self) -> str:
        return f"<ChatMessage(id={self.id}, doc_id={self.document_id}, model='{self.model_used}')>"


# Database engine and session factory
engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False},  # Required for SQLite
    echo=settings.debug,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Create all database tables if they don't exist."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """
    Dependency injection for database sessions.

    Yields a database session and ensures it's closed after use.
    Used with FastAPI's Depends() system.

    Usage in FastAPI route:
        @router.get("/items")
        def get_items(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
