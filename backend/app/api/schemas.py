"""Request/response shapes for the API.

Pydantic validates every request BEFORE our code runs: a missing, empty or too long
question gets an automatic 422 error with a clear message. These models also
generate the API documentation at /docs.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

# Memory: the last 3 exchanges (question + answer) = 6 messages.
MAX_HISTORY_MESSAGES = 6


class ChatMessage(BaseModel):
    """One earlier message, sent back by the frontend. It comes from the browser,
    so it is untrusted input: limited roles (never "system") and limited length."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    # max_length is a guardrail: very long inputs cost tokens and are a common
    # way to smuggle prompt-injection text in.
    question: str = Field(min_length=1, max_length=1000)
    # Optional: search only these files, e.g. ["02-leave-policy.pdf"]
    sources: list[str] | None = Field(default=None, max_length=10)
    # Optional: the recent conversation, oldest first, so follow-ups can be understood.
    history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value


class CitationOut(BaseModel):
    number: int
    source: str
    page: int | None
    section: str | None
    text: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    found: bool  # False -> the documents don't contain the answer (UI can style it)
    grounded: bool  # False -> no valid citation; treat the answer with caution


class DocumentOut(BaseModel):
    source: str
    title: str
    chunks: int
