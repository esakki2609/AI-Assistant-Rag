"""Embedding provider: turns text into vectors (lists of numbers).

The rest of the app only sees LangChain's `Embeddings` interface
(embed_documents / embed_query), so switching provider is a config change.
"""

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import Settings


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "gemini":
        if settings.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")
        # embed_documents() and embed_query() send different "task types" to Gemini
        # (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY): the model is tuned so that a short
        # question lands close to the passage that answers it.
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.gemini_api_key,
        )
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
