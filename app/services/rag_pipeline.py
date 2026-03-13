"""
RAG (Retrieval-Augmented Generation) Pipeline.

This is the core of the entire application - it orchestrates all the
services to answer questions about documents. Here's the flow:

    User Question
         │
         ▼
    ┌─────────────┐
    │  1. Embed    │  Convert question to vector using embedding model
    │   Question   │
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  2. Retrieve │  Find most similar chunks in ChromaDB
    │   Chunks     │  (semantic search using vector similarity)
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  3. Build    │  Combine retrieved chunks into a context string
    │   Context    │  for the LLM prompt
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  4. Generate │  Send context + question to LLM
    │   Answer     │  LLM produces answer based on context
    └──────┬──────┘
           │
           ▼
    Answer + Sources

Why RAG instead of just sending the whole document to the LLM?
1. Documents can be too long for LLM context window
2. Retrieving only relevant chunks = faster + cheaper + more accurate
3. We can show the user exactly which parts the answer came from (sources)
"""

import json
import logging
import time

from app.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService, get_llm_service
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Orchestrates the complete RAG pipeline.

    Connects embedding service, vector store, and LLM to answer
    questions about documents.

    Usage:
        pipeline = RAGPipeline()
        result = pipeline.answer_question(
            question="What is the main topic?",
            document_id=1,
            model_provider="ollama",
            top_k=5,
        )
        print(result["answer"])
        print(result["sources"])
    """

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

    def answer_question(
        self,
        question: str,
        document_id: int,
        model_provider: str | None = None,
        top_k: int | None = None,
    ) -> dict:
        """
        Answer a question about a specific document.

        This is the main entry point - it runs the complete RAG pipeline:
        embed → retrieve → build context → generate answer.

        Args:
            question: The user's question.
            document_id: ID of the document to query.
            model_provider: LLM provider ("ollama" or "openai").
            top_k: Number of relevant chunks to retrieve.

        Returns:
            Dict with keys:
                - answer: The generated answer text
                - sources: List of source chunks used
                - model_used: Which LLM model was used
                - response_time: Time taken in seconds
                - context_chunks: JSON string of chunk indices
        """
        start_time = time.time()
        top_k = top_k or settings.top_k_results

        # Step 1: Embed the question
        logger.info(f"RAG Pipeline: Embedding question for document {document_id}")
        question_embedding = self.embedding_service.embed_text(question)

        # Step 2: Retrieve relevant chunks from vector store
        logger.info(f"RAG Pipeline: Retrieving top-{top_k} chunks")
        retrieved_chunks = self.vector_store.query(
            document_id=document_id,
            query_embedding=question_embedding,
            top_k=top_k,
        )

        if not retrieved_chunks:
            return {
                "answer": "No relevant information found in the document. The document might not have been processed yet.",
                "sources": [],
                "model_used": "none",
                "response_time": round(time.time() - start_time, 2),
                "context_chunks": "[]",
            }

        # Step 3: Build context from retrieved chunks
        context = self._build_context(retrieved_chunks)

        # Step 4: Generate answer using LLM
        logger.info(f"RAG Pipeline: Generating answer with {model_provider or 'default'} LLM")
        llm = get_llm_service(model_provider)
        answer = llm.generate(question=question, context=context)

        # Calculate response time
        response_time = round(time.time() - start_time, 2)

        # Format sources for response
        sources = [
            {
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
                "relevance_score": chunk["relevance_score"],
            }
            for chunk in retrieved_chunks
        ]

        # Chunk indices as JSON for database storage
        context_chunks = json.dumps([c["chunk_index"] for c in retrieved_chunks])

        logger.info(
            f"RAG Pipeline complete: {len(sources)} sources, "
            f"{len(answer)} chars answer, {response_time}s"
        )

        return {
            "answer": answer,
            "sources": sources,
            "model_used": llm.model_name,
            "response_time": response_time,
            "context_chunks": context_chunks,
        }

    def _build_context(self, chunks: list[dict]) -> str:
        """
        Build a context string from retrieved chunks.

        Formats chunks with separators and indices so the LLM
        can reference specific parts in its answer.
        """
        context_parts = []

        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[Chunk {chunk['chunk_index']}] "
                f"(relevance: {chunk['relevance_score']:.2f})\n"
                f"{chunk['text']}"
            )

        return "\n\n---\n\n".join(context_parts)
