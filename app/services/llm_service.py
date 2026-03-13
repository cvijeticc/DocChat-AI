"""
LLM (Large Language Model) service with multi-provider support.

This module provides an abstraction layer over different LLM providers:
- Ollama: Free, runs locally on your machine
- OpenAI: Paid, cloud-based, higher quality

The abstraction uses the Strategy pattern (similar to interfaces in Java):
- LLMService is the abstract base class (like an interface)
- OllamaLLM and OpenAILLM are concrete implementations
- get_llm_service() is a factory function that returns the right provider

This design makes it easy to:
1. Switch between providers without changing other code
2. Add new providers (e.g., Anthropic, Google) later
3. Test with mock LLMs

The prompt template follows a standard RAG format:
- System message: tells the LLM its role and rules
- Context: relevant document chunks retrieved from vector search
- Question: the user's actual question
"""

import logging
from abc import ABC, abstractmethod

from app.config import settings

logger = logging.getLogger(__name__)


# ==================== Prompt Template ====================

RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant that answers questions based on the provided document context.

RULES:
1. Only answer based on the provided context below.
2. If the context doesn't contain enough information to answer, say "I don't have enough information in the document to answer this question."
3. Quote relevant parts of the document when possible.
4. Be concise and direct.

CONTEXT FROM DOCUMENT:
---
{context}
---

QUESTION: {question}

ANSWER:"""


# ==================== Abstract Base Class ====================


class LLMService(ABC):
    """
    Abstract base class for LLM providers.

    All LLM implementations must provide a generate() method that takes
    a question and context, and returns a text answer.
    """

    @abstractmethod
    def generate(self, question: str, context: str) -> str:
        """
        Generate an answer using the LLM.

        Args:
            question: The user's question.
            context: Relevant document chunks concatenated as text.

        Returns:
            The LLM's answer as a string.
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM provider is accessible."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the name of the model being used."""
        pass

    def _build_prompt(self, question: str, context: str) -> str:
        """Build the RAG prompt from template."""
        return RAG_PROMPT_TEMPLATE.format(context=context, question=question)


# ==================== Ollama Implementation ====================


class OllamaLLM(LLMService):
    """
    LLM service using Ollama (free, local).

    Ollama runs LLMs locally on your machine. No API key needed,
    no cost, full privacy. Requires Ollama to be installed and running.

    Install: https://ollama.ai
    Then run: ollama pull mistral
    """

    def __init__(self):
        self._base_url = settings.ollama_base_url
        self._model = settings.ollama_model

    def generate(self, question: str, context: str) -> str:
        """Generate answer using local Ollama model."""
        import ollama as ollama_client

        prompt = self._build_prompt(question, context)

        try:
            response = ollama_client.chat(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                options={
                    "temperature": 0.3,  # Low temperature = more focused answers
                    "num_predict": 500,  # Max tokens in response
                },
            )

            # ollama 0.6.x returns object with attributes; older returns dict
            if hasattr(response, "message"):
                answer = response.message.content
            else:
                answer = response["message"]["content"]
            logger.info(f"Ollama ({self._model}) generated {len(answer)} chars")
            return answer.strip()

        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise RuntimeError(
                f"Ollama is not available. Make sure Ollama is running "
                f"and model '{self._model}' is pulled. Error: {e}"
            )

    def is_available(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            import ollama as ollama_client

            response = ollama_client.list()
            # ollama 0.6.x returns object with .models attribute
            if hasattr(response, "models"):
                model_names = [m.model.split(":")[0] for m in response.models]
            elif isinstance(response, dict):
                model_names = [m.get("name", "").split(":")[0] for m in response.get("models", [])]
            else:
                model_names = []
            return self._model in model_names
        except Exception:
            return False

    @property
    def model_name(self) -> str:
        return f"ollama/{self._model}"


# ==================== OpenAI Implementation ====================


class OpenAILLM(LLMService):
    """
    LLM service using OpenAI API (paid, cloud-based).

    Requires an API key. Cost: ~$0.002 per query with gpt-3.5-turbo.
    Higher quality than most local models but costs money.
    """

    def __init__(self):
        self._model = settings.openai_model
        self._api_key = settings.openai_api_key

        if not self._api_key or self._api_key == "your-api-key-here":
            logger.warning("OpenAI API key not configured")

    def generate(self, question: str, context: str) -> str:
        """Generate answer using OpenAI API."""
        from openai import OpenAI

        if not self._api_key or self._api_key == "your-api-key-here":
            raise RuntimeError(
                "OpenAI API key not configured. "
                "Set OPENAI_API_KEY in your .env file."
            )

        client = OpenAI(api_key=self._api_key)
        prompt = self._build_prompt(question, context)

        try:
            response = client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on document context.",
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.3,
                max_tokens=500,
            )

            answer = response.choices[0].message.content
            logger.info(f"OpenAI ({self._model}) generated {len(answer)} chars")
            return answer.strip()

        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            raise RuntimeError(f"OpenAI API error: {e}")

    def is_available(self) -> bool:
        """Check if OpenAI API key is configured."""
        return bool(self._api_key) and self._api_key != "your-api-key-here"

    @property
    def model_name(self) -> str:
        return f"openai/{self._model}"


# ==================== Factory Function ====================


def get_llm_service(provider: str | None = None) -> LLMService:
    """
    Factory function that returns the appropriate LLM service.

    This is similar to the Factory pattern in Java - instead of
    directly instantiating classes, you call this function and it
    returns the right implementation based on the provider name.

    Args:
        provider: "ollama" or "openai". Defaults to config setting.

    Returns:
        An LLMService instance.

    Raises:
        ValueError: If provider is not supported.
    """
    provider = provider or settings.default_llm_provider

    providers = {
        "ollama": OllamaLLM,
        "openai": OpenAILLM,
    }

    if provider not in providers:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Supported: {list(providers.keys())}"
        )

    return providers[provider]()
