"""Chat and document endpoints."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.schemas import ChatRequest, ChatResponse, DocumentOut
from app.rag import RagService

router = APIRouter(tags=["chat"])


def get_rag_service(request: Request) -> RagService:
    # Built once at startup (see main.py) and stored on the app.
    return request.app.state.rag


RagDep = Annotated[RagService, Depends(get_rag_service)]


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, rag: RagDep) -> ChatResponse:
    """Answer a question in one response (simple to call and to test)."""
    result = rag.answer(body.question, body.sources)
    return ChatResponse(answer=result.answer, citations=[asdict(c) for c in result.citations])


@router.post("/chat/stream")
def chat_stream(body: ChatRequest, rag: RagDep) -> StreamingResponse:
    """Answer a question as Server-Sent Events: the UI shows words as they arrive.

    Wire format, one event per block:
        event: token          data: {"type": "token", "text": "Apply at"}
        event: done           data: {"type": "done", "citations": [...]}
    """

    def events() -> Iterator[str]:
        for event in rag.stream(body.question, body.sources):
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get("/documents", response_model=list[DocumentOut])
def documents(rag: RagDep) -> list[dict]:
    """The indexed documents, for the UI's document list."""
    return rag.list_documents()
