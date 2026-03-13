"""
Embedding service using HuggingFace sentence-transformers.

Embeddings are numerical representations (vectors) of text. Similar texts
produce similar vectors. This is the foundation of semantic search:

1. We embed each document chunk → store vectors in ChromaDB
2. When user asks a question, we embed the question
3. We find the most similar chunk vectors to the question vector
4. Those chunks are the most relevant context for answering

Model: sentence-transformers/all-MiniLM-L6-v2
- Output dimension: 384
- Fast and lightweight (~80MB)
- Good quality for English text
- Free to use (Apache 2.0 license)

Why not use OpenAI embeddings?
- Cost: OpenAI charges per token
- Privacy: text is sent to OpenAI servers
- This model runs 100% locally = free + private
"""

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Generates text embeddings using a local HuggingFace model.

    Uses the singleton pattern: the model is loaded once into memory
    and reused for all subsequent embedding requests. This is important
    because loading the model takes a few seconds.

    Usage:
        service = EmbeddingService()
        vector = service.embed_text("What is machine learning?")
        # vector is a list of 384 floats

        vectors = service.embed_texts(["text1", "text2", "text3"])
        # vectors is a list of 3 vectors, each with 384 floats
    """

    _instance = None
    _model = None

    def __new__(cls):
        """Singleton pattern - only one instance exists."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Load the embedding model if not already loaded."""
        if self._model is None:
            self._load_model()

    def _load_model(self) -> None:
        """Download and load the sentence transformer model."""
        model_name = settings.embedding_model
        logger.info(f"Loading embedding model: {model_name}")
        try:
            self._model = SentenceTransformer(model_name)
            # Test the model
            test_embedding = self._model.encode("test")
            self._dimension = len(test_embedding)
            logger.info(
                f"Embedding model loaded successfully. "
                f"Dimension: {self._dimension}"
            )
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise RuntimeError(f"Could not load embedding model '{model_name}': {e}")

    @property
    def dimension(self) -> int:
        """Return the embedding dimension (384 for MiniLM)."""
        return self._dimension

    def embed_text(self, text: str) -> list[float]:
        """
        Generate embedding vector for a single text.

        Args:
            text: Input text to embed.

        Returns:
            List of floats representing the embedding vector.
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")

        embedding = self._model.encode(text, normalize_embeddings=True)

        # Convert numpy array to Python list for JSON serialization
        return embedding.tolist()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embedding vectors for multiple texts (batch processing).

        Batch processing is much faster than embedding one text at a time
        because the model can process multiple inputs in parallel.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors (one per input text).
        """
        if not texts:
            return []

        # Filter out empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise ValueError("All texts are empty")

        logger.info(f"Embedding {len(valid_texts)} texts in batch")

        embeddings = self._model.encode(
            valid_texts,
            normalize_embeddings=True,
            show_progress_bar=len(valid_texts) > 50,
            batch_size=32,
        )

        return embeddings.tolist()

    def similarity(self, text1: str, text2: str) -> float:
        """
        Calculate cosine similarity between two texts.

        Returns a value between -1 and 1:
        - 1.0 = identical meaning
        - 0.0 = unrelated
        - -1.0 = opposite meaning

        This is useful for testing and debugging.
        """
        vec1 = np.array(self.embed_text(text1))
        vec2 = np.array(self.embed_text(text2))

        # Cosine similarity (vectors are already normalized)
        return float(np.dot(vec1, vec2))
