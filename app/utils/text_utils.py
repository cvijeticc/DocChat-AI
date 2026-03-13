"""
Text utility functions.

Helper functions for text processing used across the application.
"""

import re


def clean_text(text: str) -> str:
    """
    Clean and normalize text content.

    - Removes excessive whitespace
    - Normalizes line breaks
    - Strips leading/trailing whitespace
    """
    # Replace multiple spaces with single space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace 3+ newlines with 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def count_words(text: str) -> int:
    """Count the number of words in text."""
    return len(text.split())


def truncate_text(text: str, max_length: int = 200) -> str:
    """Truncate text to max_length, adding ellipsis if truncated."""
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def get_file_type(filename: str) -> str:
    """Extract file extension from filename."""
    if "." in filename:
        return filename.rsplit(".", 1)[1].lower()
    return ""


def format_file_size(size_bytes: int) -> str:
    """Convert bytes to human-readable file size."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"
