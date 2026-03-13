"""
Tests for document processing service.

Tests text extraction from different file formats.
"""

import os
import tempfile

import pytest

from app.services.document_processor import DocumentProcessor, DocumentProcessingError


class TestDocumentProcessor:
    """Tests for DocumentProcessor."""

    def setup_method(self):
        """Create a fresh processor for each test."""
        self.processor = DocumentProcessor()

    def test_process_txt_file(self, sample_txt_path):
        """Test processing a plain text file."""
        text = self.processor.process(sample_txt_path)

        assert len(text) > 0
        assert "Machine Learning" in text
        os.unlink(sample_txt_path)

    def test_process_nonexistent_file(self):
        """Processing a nonexistent file should raise an error."""
        with pytest.raises(DocumentProcessingError, match="File not found"):
            self.processor.process("/nonexistent/file.txt")

    def test_unsupported_format(self):
        """Unsupported file formats should raise an error."""
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"test content")
            f_path = f.name

        with pytest.raises(DocumentProcessingError, match="Unsupported"):
            self.processor.process(f_path)

        os.unlink(f_path)

    def test_empty_txt_file(self):
        """Empty text files should raise an error."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as f:
            f.write("")
            f_path = f.name

        with pytest.raises(DocumentProcessingError, match="empty"):
            self.processor.process(f_path)

        os.unlink(f_path)

    def test_supported_formats(self):
        """Check that supported formats are correctly defined."""
        assert ".pdf" in DocumentProcessor.SUPPORTED_FORMATS
        assert ".docx" in DocumentProcessor.SUPPORTED_FORMATS
        assert ".txt" in DocumentProcessor.SUPPORTED_FORMATS
        assert ".xyz" not in DocumentProcessor.SUPPORTED_FORMATS
