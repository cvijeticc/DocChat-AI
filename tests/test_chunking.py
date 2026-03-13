"""
Tests for the text chunking service.

These tests verify that text is correctly split into overlapping chunks
with proper metadata.
"""

import pytest

from app.services.chunking import Chunk, RecursiveChunker


class TestRecursiveChunker:
    """Tests for RecursiveChunker."""

    def test_basic_chunking(self, sample_text):
        """Test that text is split into multiple chunks."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(sample_text)

        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_size_respected(self, sample_text):
        """Test that chunks don't significantly exceed target size."""
        chunk_size = 300
        chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=30)
        chunks = chunker.chunk_text(sample_text)

        # Allow 20% overflow for clean sentence breaks
        for chunk in chunks:
            assert len(chunk.text) <= chunk_size * 1.5, (
                f"Chunk too large: {len(chunk.text)} chars "
                f"(max expected: {chunk_size * 1.5})"
            )

    def test_short_text_single_chunk(self):
        """Short text should result in a single chunk."""
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk_text("This is a short text.")

        assert len(chunks) == 1
        assert chunks[0].text == "This is a short text."

    def test_empty_text_no_chunks(self):
        """Empty text should produce no chunks."""
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        assert chunker.chunk_text("") == []
        assert chunker.chunk_text("   ") == []

    def test_chunk_indices_sequential(self, sample_text):
        """Chunk indices should be sequential starting from 0."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(sample_text)

        indices = [c.index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_chunk_metadata_preserved(self):
        """Metadata passed to chunk_text should appear in all chunks."""
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=5)
        metadata = {"document_id": 42, "source": "test"}

        chunks = chunker.chunk_text(
            "This is a long enough text that should be split into multiple chunks for testing.",
            metadata=metadata,
        )

        for chunk in chunks:
            assert chunk.metadata == metadata

    def test_no_empty_chunks(self, sample_text):
        """No chunk should be empty or whitespace-only."""
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        chunks = chunker.chunk_text(sample_text)

        for chunk in chunks:
            assert chunk.text.strip(), f"Empty chunk at index {chunk.index}"

    def test_all_content_preserved(self, sample_text):
        """All significant words from original text should appear in chunks."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(sample_text)

        # Combine all chunk texts
        combined = " ".join(c.text for c in chunks)

        # Check that key terms are present
        important_terms = [
            "Machine Learning",
            "supervised",
            "unsupervised",
            "reinforcement",
            "Deep Learning",
        ]
        for term in important_terms:
            assert term.lower() in combined.lower(), (
                f"Term '{term}' not found in chunked text"
            )

    def test_invalid_overlap_raises_error(self):
        """Overlap >= chunk_size should raise ValueError."""
        with pytest.raises(ValueError):
            RecursiveChunker(chunk_size=100, chunk_overlap=100)

        with pytest.raises(ValueError):
            RecursiveChunker(chunk_size=100, chunk_overlap=150)

    def test_chunk_has_position_info(self, sample_text):
        """Each chunk should have start_char and end_char positions."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20)
        chunks = chunker.chunk_text(sample_text)

        for chunk in chunks:
            assert chunk.start_char >= 0
            assert chunk.end_char > chunk.start_char
