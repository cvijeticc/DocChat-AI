"""
Document processing service.

Handles parsing different document formats (PDF, DOCX, TXT) into plain text.
This is the first step in the RAG pipeline: we need to extract raw text
from uploaded files before we can chunk and embed it.

Supported formats:
- PDF: uses PyPDF2 to extract text from each page
- DOCX: uses python-docx to extract text from paragraphs
- TXT: reads raw text content
"""

import logging
from pathlib import Path

from PyPDF2 import PdfReader
from docx import Document as DocxDocument

logger = logging.getLogger(__name__)


class DocumentProcessingError(Exception):
    """Raised when document processing fails."""

    pass


class DocumentProcessor:
    """
    Processes uploaded documents and extracts plain text content.

    Think of this as a universal "text extractor" - no matter what format
    the file is in (PDF, Word, or plain text), this class converts it
    into a simple string that we can then chunk and embed.
    """

    # Map of supported file extensions to their processing methods
    SUPPORTED_FORMATS = {".pdf", ".docx", ".txt"}

    def process(self, file_path: str | Path) -> str:
        """
        Extract text from a document file.

        Args:
            file_path: Path to the document file.

        Returns:
            Extracted plain text content.

        Raises:
            DocumentProcessingError: If the file can't be processed.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise DocumentProcessingError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()

        if suffix not in self.SUPPORTED_FORMATS:
            raise DocumentProcessingError(
                f"Unsupported file format: {suffix}. "
                f"Supported: {', '.join(self.SUPPORTED_FORMATS)}"
            )

        try:
            if suffix == ".pdf":
                return self._process_pdf(file_path)
            elif suffix == ".docx":
                return self._process_docx(file_path)
            elif suffix == ".txt":
                return self._process_txt(file_path)
            else:
                raise DocumentProcessingError(f"No processor for format: {suffix}")
        except DocumentProcessingError:
            raise
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            raise DocumentProcessingError(f"Failed to process {file_path.name}: {str(e)}")

    def _process_pdf(self, file_path: Path) -> str:
        """
        Extract text from a PDF file using PyPDF2.

        Iterates through each page and concatenates the text.
        Each page's text is separated by a newline.
        """
        logger.info(f"Processing PDF: {file_path.name}")

        reader = PdfReader(str(file_path))

        if len(reader.pages) == 0:
            raise DocumentProcessingError("PDF has no pages")

        pages_text = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                pages_text.append(text.strip())

        full_text = "\n\n".join(pages_text)

        if not full_text.strip():
            raise DocumentProcessingError(
                "Could not extract text from PDF. "
                "The file might be scanned/image-based."
            )

        logger.info(f"Extracted {len(full_text)} characters from {len(reader.pages)} pages")
        return full_text

    def _process_docx(self, file_path: Path) -> str:
        """
        Extract text from a Word document using python-docx.

        Reads all paragraphs and joins them with newlines.
        Preserves paragraph structure.
        """
        logger.info(f"Processing DOCX: {file_path.name}")

        doc = DocxDocument(str(file_path))

        paragraphs = []
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                paragraphs.append(text)

        full_text = "\n\n".join(paragraphs)

        if not full_text.strip():
            raise DocumentProcessingError("DOCX file is empty or contains no text")

        logger.info(f"Extracted {len(full_text)} characters from {len(paragraphs)} paragraphs")
        return full_text

    def _process_txt(self, file_path: Path) -> str:
        """
        Read plain text file.

        Tries UTF-8 encoding first, falls back to latin-1.
        """
        logger.info(f"Processing TXT: {file_path.name}")

        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning(f"UTF-8 failed for {file_path.name}, trying latin-1")
            text = file_path.read_text(encoding="latin-1")

        if not text.strip():
            raise DocumentProcessingError("Text file is empty")

        logger.info(f"Read {len(text)} characters")
        return text


# Singleton instance
document_processor = DocumentProcessor()
