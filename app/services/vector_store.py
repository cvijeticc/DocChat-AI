"""
Vector store service using ChromaDB.

ChromaDB is a vector database - it stores embedding vectors and allows
fast similarity search. Think of it like a regular database, but instead
of searching by exact values (WHERE name = 'John'), you search by
semantic similarity (find texts similar to "machine learning").

How it works:
1. Store: embed chunk text → store vector + text + metadata in ChromaDB
2. Query: embed question → find nearest vectors → return matching chunks

We create one ChromaDB "collection" per document, which makes it easy to:
- Search within a specific document
- Delete all data for a document when it's removed

ChromaDB stores data on disk (persistent), so vectors survive server restarts.
"""

import logging

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.services.chunking import Chunk

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Manages vector storage and retrieval using ChromaDB.

    Each document gets its own collection (namespace) in ChromaDB.
    Collections are named "doc_{document_id}" for easy management.

    Usage:
        store = VectorStore()

        # Store document chunks
        store.add_document(doc_id=1, chunks=[...], embeddings=[[...], ...])

        # Search for relevant chunks
        results = store.query(doc_id=1, query_embedding=[...], top_k=5)

        # Delete a document's vectors
        store.delete_document(doc_id=1)
    """

    def __init__(self):
        """Initialize ChromaDB client with persistent storage."""
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        logger.info(f"ChromaDB initialized at: {settings.chroma_path}")

    def _collection_name(self, document_id: int) -> str:
        """Generate collection name for a document."""
        return f"doc_{document_id}"

    def add_document(
        self,
        document_id: int,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> int:
        """
        Store document chunks and their embeddings in ChromaDB.

        Args:
            document_id: The document's database ID.
            chunks: List of text chunks from the document.
            embeddings: Corresponding embedding vectors for each chunk.

        Returns:
            Number of chunks stored.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(embeddings)} embeddings"
            )

        collection_name = self._collection_name(document_id)

        # Create or get collection for this document
        collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"document_id": str(document_id)},
        )

        # Prepare data for ChromaDB
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "chunk_index": chunk.index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            }
            for chunk in chunks
        ]

        # Add to collection (ChromaDB handles batching internally)
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        logger.info(
            f"Stored {len(chunks)} chunks for document {document_id} "
            f"in collection '{collection_name}'"
        )

        return len(chunks)

    def query(
        self,
        document_id: int,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """
        Find the most relevant chunks for a query.

        Uses cosine similarity to find chunks whose embeddings are
        closest to the query embedding. Returns chunks sorted by
        relevance (most relevant first).

        Args:
            document_id: Which document to search in.
            query_embedding: Embedding vector of the user's question.
            top_k: Number of results to return.

        Returns:
            List of dicts with keys: text, chunk_index, relevance_score
        """
        collection_name = self._collection_name(document_id)

        try:
            collection = self._client.get_collection(name=collection_name)
        except Exception:
            logger.warning(f"Collection '{collection_name}' not found")
            return []

        # Query ChromaDB for nearest neighbors
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # Format results
        formatted = []
        if results and results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                # ChromaDB returns L2 distance; convert to similarity score
                # Lower distance = more similar, so we invert it
                distance = results["distances"][0][i]
                similarity = 1 / (1 + distance)  # Maps to (0, 1]

                formatted.append(
                    {
                        "text": doc,
                        "chunk_index": results["metadatas"][0][i].get("chunk_index", i),
                        "relevance_score": round(similarity, 4),
                    }
                )

        logger.info(
            f"Query returned {len(formatted)} results from document {document_id}"
        )

        return formatted

    def delete_document(self, document_id: int) -> bool:
        """
        Delete all vectors for a document.

        Args:
            document_id: The document to remove.

        Returns:
            True if deleted, False if not found.
        """
        collection_name = self._collection_name(document_id)

        try:
            self._client.delete_collection(name=collection_name)
            logger.info(f"Deleted collection '{collection_name}'")
            return True
        except Exception as e:
            logger.warning(f"Could not delete collection '{collection_name}': {e}")
            return False

    def document_exists(self, document_id: int) -> bool:
        """Check if vectors exist for a document."""
        collection_name = self._collection_name(document_id)
        try:
            collection = self._client.get_collection(name=collection_name)
            return collection.count() > 0
        except Exception:
            return False

    def get_stats(self) -> dict:
        """Get vector store statistics."""
        collections = self._client.list_collections()
        return {
            "total_collections": len(collections),
            "collections": [
                {
                    "name": col.name,
                    "count": col.count(),
                }
                for col in collections
            ],
        }
