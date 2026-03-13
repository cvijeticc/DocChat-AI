"""
Tests for the RAG pipeline.

Tests the end-to-end flow: embed question → retrieve chunks → generate answer.
Uses mock LLM to avoid requiring Ollama/OpenAI during testing.
"""

import pytest
from unittest.mock import patch, MagicMock

from app.services.chunking import Chunk, RecursiveChunker
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


class TestRAGPipelineComponents:
    """Test individual RAG pipeline components working together."""

    @pytest.fixture(autouse=True)
    def setup(self, sample_text):
        """Set up test components."""
        self.sample_text = sample_text
        self.embedding_service = EmbeddingService()

    def test_chunk_and_embed_pipeline(self):
        """Test chunking → embedding pipeline produces valid vectors."""
        # Step 1: Chunk text
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(self.sample_text)
        assert len(chunks) > 0

        # Step 2: Embed chunks
        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedding_service.embed_texts(chunk_texts)

        # Verify
        assert len(embeddings) == len(chunks)
        assert all(len(e) == 384 for e in embeddings)

    def test_store_and_retrieve_pipeline(self):
        """Test storing chunks in vector DB and retrieving them."""
        # Create test data
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(self.sample_text)
        chunk_texts = [c.text for c in chunks]
        embeddings = self.embedding_service.embed_texts(chunk_texts)

        # Store in vector DB
        vector_store = VectorStore()
        doc_id = 9999  # Test document ID
        vector_store.add_document(doc_id, chunks, embeddings)

        try:
            # Query for relevant chunks
            question = "What is supervised learning?"
            question_embedding = self.embedding_service.embed_text(question)
            results = vector_store.query(doc_id, question_embedding, top_k=3)

            # Verify results
            assert len(results) > 0
            assert len(results) <= 3

            # Results should have required fields
            for result in results:
                assert "text" in result
                assert "chunk_index" in result
                assert "relevance_score" in result
                assert result["relevance_score"] > 0

            # The most relevant chunk should mention supervised learning
            top_result = results[0]
            assert "supervised" in top_result["text"].lower() or "learning" in top_result["text"].lower()

        finally:
            # Cleanup
            vector_store.delete_document(doc_id)

    def test_semantic_search_relevance(self):
        """Test that semantic search returns relevant results."""
        # Create chunks with distinct topics
        texts = [
            "Python is a programming language used for web development and data science.",
            "The sun is a star at the center of our solar system.",
            "Machine learning algorithms can classify images and detect objects.",
            "Cooking requires ingredients, proper temperature, and timing.",
            "Neural networks are inspired by the human brain structure.",
        ]

        chunks = [
            Chunk(text=t, index=i, start_char=0, end_char=len(t))
            for i, t in enumerate(texts)
        ]
        embeddings = self.embedding_service.embed_texts(texts)

        vector_store = VectorStore()
        doc_id = 8888

        vector_store.add_document(doc_id, chunks, embeddings)

        try:
            # Query about ML should return ML-related chunks first
            q_embedding = self.embedding_service.embed_text(
                "How do machine learning models work?"
            )
            results = vector_store.query(doc_id, q_embedding, top_k=2)

            # Top results should be about ML/neural networks
            top_texts = [r["text"].lower() for r in results]
            assert any("machine learning" in t or "neural" in t for t in top_texts)

        finally:
            vector_store.delete_document(doc_id)
