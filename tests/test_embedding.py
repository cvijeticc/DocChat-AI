"""
Tests for the embedding service.

Tests that the HuggingFace sentence-transformer model correctly
generates embeddings with expected properties.

Note: These tests require downloading the model (~80MB) on first run.
"""

import pytest

from app.services.embedding_service import EmbeddingService


class TestEmbeddingService:
    """Tests for EmbeddingService."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Create embedding service (loads model once)."""
        self.service = EmbeddingService()

    def test_embed_single_text(self):
        """Test embedding a single text returns correct dimensions."""
        embedding = self.service.embed_text("What is machine learning?")

        assert isinstance(embedding, list)
        assert len(embedding) == 384  # MiniLM dimension
        assert all(isinstance(v, float) for v in embedding)

    def test_embed_batch(self):
        """Test batch embedding returns correct number of vectors."""
        texts = [
            "What is AI?",
            "How does deep learning work?",
            "Explain neural networks.",
        ]
        embeddings = self.service.embed_texts(texts)

        assert len(embeddings) == 3
        assert all(len(e) == 384 for e in embeddings)

    def test_similar_texts_have_high_similarity(self):
        """Semantically similar texts should have high cosine similarity."""
        score = self.service.similarity(
            "Machine learning is a type of artificial intelligence.",
            "AI and ML are closely related fields.",
        )

        # Similar texts should have similarity > 0.5
        assert score > 0.5, f"Expected high similarity, got {score}"

    def test_different_texts_have_low_similarity(self):
        """Unrelated texts should have lower cosine similarity."""
        score = self.service.similarity(
            "Machine learning algorithms process data.",
            "The weather today is sunny and warm.",
        )

        # Different texts should have lower similarity
        assert score < 0.5, f"Expected low similarity, got {score}"

    def test_empty_text_raises_error(self):
        """Embedding empty text should raise an error."""
        with pytest.raises(ValueError, match="empty"):
            self.service.embed_text("")

        with pytest.raises(ValueError, match="empty"):
            self.service.embed_text("   ")

    def test_embedding_deterministic(self):
        """Same text should always produce the same embedding."""
        text = "Deterministic embedding test."
        emb1 = self.service.embed_text(text)
        emb2 = self.service.embed_text(text)

        # Should be exactly equal
        assert emb1 == emb2

    def test_singleton_pattern(self):
        """Multiple instances should share the same model."""
        service1 = EmbeddingService()
        service2 = EmbeddingService()

        # Same instance (singleton)
        assert service1 is service2

    def test_dimension_property(self):
        """Dimension property should return 384 for MiniLM."""
        assert self.service.dimension == 384
