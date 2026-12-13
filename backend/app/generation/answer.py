"""The RAG answer flow: retrieve -> relevance filter -> prompt -> LLM -> answer + citations.

Guardrails in this flow (layered: each one catches what the others miss):
1. Relevance threshold  - chunks below min_score are dropped; if none remain we answer
                          "not found" WITHOUT calling the LLM (saves time and quota).
2. Prompt rules         - the LLM must answer only from the sources (see prompt.py).
3. Grounding flag       - an answer with no valid citation is marked grounded=False
                          and logged: it may contain unsupported claims.
4. LLM error handling   - timeouts/quota errors become a clear LLMUnavailableError
                          instead of a crash or a half-finished stream.
"""

import logging
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.generation.prompt import NOT_FOUND_ANSWER, build_messages
from app.retrieval.retriever import RetrievedChunk, retrieve

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[(\d+)\]")
LLM_ERROR_MESSAGE = "The AI service is busy or unavailable right now. Please try again shortly."


class LLMUnavailableError(RuntimeError):
    """The LLM call failed (timeout, quota, network). Shown to users as a friendly message."""


@dataclass
class Citation:
    number: int  # the [n] used in the answer text
    source: str
    page: int | None
    section: str | None
    text: str  # the chunk text, so the UI can show the exact passage


@dataclass
class RagAnswer:
    answer: str
    citations: list[Citation]  # only the sources the answer actually cites
    found: bool  # False when the documents don't contain the answer
    grounded: bool  # True when the answer cites at least one source
    retrieved: list[RetrievedChunk]  # what was sent to the LLM (useful for debugging)


def extract_citations(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Map '[1]', '[3]' in the answer back to the chunks they refer to.
    Numbers outside the range (an LLM mistake) are ignored, never trusted."""
    citations: list[Citation] = []
    seen: set[int] = set()
    for match in CITATION_PATTERN.finditer(answer):
        number = int(match.group(1))
        if number in seen or not 1 <= number <= len(chunks):
            continue
        seen.add(number)
        chunk = chunks[number - 1]
        citations.append(Citation(number, chunk.source, chunk.page, chunk.section, chunk.text))
    return citations


def _relevant_chunks(
    question: str,
    collection: Collection,
    embeddings: Embeddings,
    top_k: int,
    sources: list[str] | None,
    min_score: float | None,
) -> list[RetrievedChunk]:
    chunks = retrieve(question, collection, embeddings, top_k=top_k, sources=sources)
    if min_score is None:
        return chunks
    relevant = [chunk for chunk in chunks if chunk.score >= min_score]
    if chunks and not relevant:
        logger.info("No chunk above min_score %.2f (best %.3f)", min_score, chunks[0].score)
    return relevant


def _finish(answer: str, chunks: list[RetrievedChunk]) -> RagAnswer:
    citations = extract_citations(answer, chunks)
    found = NOT_FOUND_ANSWER not in answer
    grounded = found and bool(citations)
    if found and not grounded:
        logger.warning("Answer has no valid citations (possibly ungrounded): %.120s", answer)
    return RagAnswer(answer, citations, found=found, grounded=grounded, retrieved=chunks)


def answer_question(
    question: str,
    *,
    collection: Collection,
    embeddings: Embeddings,
    llm: BaseChatModel,
    top_k: int,
    sources: list[str] | None = None,
    min_score: float | None = None,
) -> RagAnswer:
    chunks = _relevant_chunks(question, collection, embeddings, top_k, sources, min_score)
    if not chunks:
        # Nothing relevant: answer honestly, without spending an LLM call.
        return RagAnswer(NOT_FOUND_ANSWER, [], found=False, grounded=False, retrieved=[])

    try:
        response = llm.invoke(build_messages(question, chunks))
    except Exception as error:  # any provider error: timeout, quota, network...
        logger.exception("LLM call failed")
        raise LLMUnavailableError(LLM_ERROR_MESSAGE) from error

    return _finish(response.text.strip(), chunks)


def stream_answer(
    question: str,
    *,
    collection: Collection,
    embeddings: Embeddings,
    llm: BaseChatModel,
    top_k: int,
    sources: list[str] | None = None,
    min_score: float | None = None,
) -> Iterator[dict]:
    """Same flow as answer_question, but yields the answer piece by piece:

        {"type": "token", "text": "..."}                         many times
        {"type": "done", "citations": [...], "found", "grounded"}  once, at the end
        {"type": "error", "message": "..."}                       instead of "done" on failure

    Citations come last because we only know which [n] the answer used once it is complete.
    """
    chunks = _relevant_chunks(question, collection, embeddings, top_k, sources, min_score)
    if not chunks:
        yield {"type": "token", "text": NOT_FOUND_ANSWER}
        yield {"type": "done", "citations": [], "found": False, "grounded": False}
        return

    parts: list[str] = []
    try:
        for piece in llm.stream(build_messages(question, chunks)):
            if piece.text:
                parts.append(piece.text)
                yield {"type": "token", "text": piece.text}
    except Exception:
        # The HTTP response has already started (status 200 was sent), so we can't
        # change the status code anymore: we tell the client with an "error" event.
        logger.exception("LLM stream failed")
        yield {"type": "error", "message": LLM_ERROR_MESSAGE}
        return

    result = _finish("".join(parts).strip(), chunks)
    yield {
        "type": "done",
        "citations": [asdict(citation) for citation in result.citations],
        "found": result.found,
        "grounded": result.grounded,
    }
