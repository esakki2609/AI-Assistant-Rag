"""Chat model provider. The rest of the app only sees LangChain's `BaseChatModel`
(invoke / stream), so switching Gemini <-> Groq is a one-line .env change."""

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.core.config import Settings


def get_chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "gemini":
        if settings.gemini_api_key is None:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")
        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.gemini_api_key,
            thinking_config={"thinking_level": settings.llm_thinking_level},
            max_output_tokens=settings.llm_max_output_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,  # one retry for a temporary error; don't make the user wait longer
        )
    if settings.llm_provider == "groq":
        if settings.groq_api_key is None:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")
        return ChatGroq(
            model=settings.llm_fallback_model,
            api_key=settings.groq_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_output_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,
        )
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")
