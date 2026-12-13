"""Chat and document endpoints."""

import json
import logging
from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import ChatRequest, ChatResponse, DocumentOut
from app.generation.answer import LLMUnavailableError
from app.guardrails import looks_like_prompt_injection
from app.rag import RagService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


def get_rag_service(request: Request) -> RagService:
    # Built once at startup (see main.py) and stored on the app.
    return request.app.state.rag


RagDep = Annotated[RagService, Depends(get_rag_service)]


def check_request(body: ChatRequest, rag: RagService) -> None:
    """Input guardrails that need the app (Pydantic already checked length and blanks).
    Raises 400 before any embedding or LLM call is made."""
    # Earlier user messages come from the browser too, so they get the same check.
    user_texts = [body.question] + [m.content for m in body.history if m.role == "user"]
    if any(looks_like_prompt_injection(text) for text in user_texts):
        logger.warning("Rejected possible prompt injection: %.120s", body.question)
        raise HTTPException(
            status_code=400,
            detail="This question can't be processed. Please ask about ETech policies.",
        )
    if body.sources:
        known = {document["source"] for document in rag.list_documents()}
        unknown = sorted(set(body.sources) - known)
        if unknown:
            raise HTTPException(status_code=400, detail=f"Unknown documents: {unknown}")


def _history(body: ChatRequest) -> list[dict]:
    return [message.model_dump() for message in body.history]


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, rag: RagDep) -> ChatResponse:
    """Answer a question in one response (simple to call and to test)."""
    check_request(body, rag)
    try:
        result = rag.answer(body.question, body.sources, _history(body))
    except LLMUnavailableError as error:
        # 503 = "service temporarily unavailable": the client may retry later.
        raise HTTPException(status_code=503, detail=str(error)) from error
    return ChatResponse(
        answer=result.answer,
        citations=[asdict(c) for c in result.citations],
        found=result.found,
        grounded=result.grounded,
    )


@router.post("/chat/stream")
def chat_stream(body: ChatRequest, rag: RagDep) -> StreamingResponse:
    """Answer a question as Server-Sent Events: the UI shows words as they arrive.

    Wire format, one event per block:
        event: token          data: {"type": "token", "text": "Apply at"}
        event: done           data: {"type": "done", "citations": [...], ...}
        event: error          data: {"type": "error", "message": "..."}   (on failure)
    """
    check_request(body, rag)  # runs BEFORE streaming starts, so a 400 is still possible

    def events() -> Iterator[str]:
        for event in rag.stream(body.question, body.sources, _history(body)):
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get("/documents", response_model=list[DocumentOut])
def documents(rag: RagDep) -> list[dict]:
    """The indexed documents, for the UI's document list."""
    return rag.list_documents()
