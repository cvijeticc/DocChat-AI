"""
Text chunking service.

After extracting text from a document, we need to split it into smaller pieces
(chunks) before we can create embeddings. This is because:

1. Embedding models have a maximum input length (typically 256-512 tokens)
2. Smaller chunks give more precise search results
3. LLMs have context limits, so we need to pick the most relevant chunks

This module implements a "recursive" chunking strategy:
- First tries to split by paragraphs (\\n\\n)
- Then by sentences (. ! ?)
- Finally by characters if needed

Each chunk has an overlap with the previous chunk to preserve context
at the boundaries (so we don't cut sentences in half).
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """
    A single chunk of text from a document.

    Attributes:
        text: The actual text content of the chunk.
        index: Position of this chunk in the document (0-based).
        start_char: Starting character position in the original text.
        end_char: Ending character position in the original text.
        metadata: Additional info (source document, etc.)
    """

    text: str
    index: int
    start_char: int
    end_char: int
    metadata: dict | None = None


class RecursiveChunker:
    """
    Splits text into overlapping chunks using a recursive strategy.

    The recursive approach means we try the "cleanest" split first
    (paragraphs), and only fall back to smaller units (sentences, chars)
    if the chunks are still too large.

    Parameters:
        chunk_size: Target size of each chunk in characters (default: 500).
        chunk_overlap: Number of overlapping characters between chunks (default: 50).

    Example:
        chunker = RecursiveChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk_text("Your long document text here...")
        for chunk in chunks:
            print(f"Chunk {chunk.index}: {chunk.text[:50]}...")
    """

    # Separators ordered from "cleanest" to "last resort"
    SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        """
        Split text into overlapping chunks.

        Args:
            text: The full text to split.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects with text and position info.
        """
        if not text or not text.strip():
            return []

        # Clean up the text (normalize whitespace)
        text = text.strip()

        # Split using recursive strategy
        raw_chunks = self._recursive_split(text, self.SEPARATORS)

        # Merge small chunks and create Chunk objects with positions
        chunks = self._merge_and_create_chunks(raw_chunks, text, metadata)

        logger.info(
            f"Split text ({len(text)} chars) into {len(chunks)} chunks "
            f"(target size: {self.chunk_size}, overlap: {self.chunk_overlap})"
        )

        return chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """
        Recursively split text using progressively finer separators.

        Tries each separator in order. If resulting pieces are still
        too large, tries the next (finer) separator on those pieces.
        """
        if len(text) <= self.chunk_size:
            return [text]

        # Try each separator
        for separator in separators:
            if separator == "":
                # Last resort: split by character count
                return self._split_by_chars(text)

            if separator not in text:
                continue

            parts = text.split(separator)
            result = []
            current = ""

            for part in parts:
                # Would adding this part exceed chunk size?
                test = current + separator + part if current else part

                if len(test) <= self.chunk_size:
                    current = test
                else:
                    if current:
                        result.append(current)
                    # If the part itself is too large, split it further
                    if len(part) > self.chunk_size:
                        # Get remaining separators (finer granularity)
                        remaining_seps = separators[separators.index(separator) + 1 :]
                        sub_chunks = self._recursive_split(part, remaining_seps)
                        result.extend(sub_chunks)
                        current = ""
                    else:
                        current = part

            if current:
                result.append(current)

            if len(result) > 1:
                return result

        # Fallback: split by characters
        return self._split_by_chars(text)

    def _split_by_chars(self, text: str) -> list[str]:
        """Split text into fixed-size character chunks (last resort)."""
        chunks = []
        for i in range(0, len(text), self.chunk_size):
            chunks.append(text[i : i + self.chunk_size])
        return chunks

    def _merge_and_create_chunks(
        self, raw_chunks: list[str], original_text: str, metadata: dict | None
    ) -> list[Chunk]:
        """
        Merge small chunks together and add overlap between chunks.

        This ensures that:
        1. No chunk is too small (merged with neighbors)
        2. Each chunk overlaps with the previous one for context continuity
        """
        if not raw_chunks:
            return []

        # Step 1: Merge very small chunks (< 20% of target size)
        min_size = self.chunk_size // 5
        merged = []
        buffer = ""

        for raw in raw_chunks:
            if buffer:
                combined = buffer + " " + raw
                if len(combined) <= self.chunk_size:
                    buffer = combined
                else:
                    merged.append(buffer)
                    buffer = raw
            else:
                buffer = raw

            if len(buffer) >= min_size and len(buffer) <= self.chunk_size:
                merged.append(buffer)
                buffer = ""

        if buffer:
            if merged and len(buffer) < min_size:
                # Append tiny remainder to last chunk
                last = merged[-1]
                if len(last) + len(buffer) + 1 <= self.chunk_size * 1.2:
                    merged[-1] = last + " " + buffer
                else:
                    merged.append(buffer)
            else:
                merged.append(buffer)

        # Step 2: Add overlap and create Chunk objects
        chunks = []
        char_position = 0

        for i, text in enumerate(merged):
            clean_text = text.strip()
            if not clean_text:
                continue

            # Find actual position in original text
            pos = original_text.find(clean_text[:50], max(0, char_position - 100))
            start = pos if pos >= 0 else char_position

            chunk = Chunk(
                text=clean_text,
                index=i,
                start_char=start,
                end_char=start + len(clean_text),
                metadata=metadata,
            )
            chunks.append(chunk)
            char_position = start + len(clean_text) - self.chunk_overlap

        return chunks
