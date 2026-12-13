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
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.generation.prompt import NOT_FOUND_ANSWER, NOT_FOUND_MARKER, build_messages
from app.retrieval.retriever import RetrievedChunk, retrieve

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[(\d+)\]")
LLM_ERROR_MESSAGE = "The AI service is busy or unavailable right now. Please try again shortly."
QUOTA_ERROR_MESSAGE = (
    "The AI service's usage limit has been reached (free tier). Please try again later."
)


def _user_message(error: Exception) -> str:
    """Tell the user WHY when we know it: a used-up quota won't fix itself in a few seconds."""
    text = str(error)
    if "429" in text or "RESOURCE_EXHAUSTED" in text or "rate limit" in text.lower():
        return QUOTA_ERROR_MESSAGE
    return LLM_ERROR_MESSAGE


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


def search_queries(question: str, history: list[dict[str, str]] | None) -> list[str]:
    """Memory for retrieval. A follow-up like "Can I carry them forward?" doesn't say
    WHAT "them" is, so we ALSO search with the previous question + the current one.
    We keep the plain question too: if the user changed topic, the old question
    would otherwise pull the search toward the old topic.
    (Cheap: no extra LLM call. Upgrade path: let an LLM rewrite it as a standalone question.)
    """
    previous_questions = [m["content"] for m in history or [] if m["role"] == "user"]
    if not previous_questions:
        return [question]
    return [question, f"{previous_questions[-1]}\n{question}"]


def _relevant_chunks(
    queries: list[str],
    collection: Collection,
    embeddings: Embeddings,
    top_k: int,
    sources: list[str] | None,
    min_score: float | None,
) -> list[RetrievedChunk]:
    # Search with every query, then take turns: 1st result of each, 2nd of each, ...
    # (Not "highest score wins": after a topic change, the OLD topic can score higher.)
    result_lists = [
        retrieve(query, collection, embeddings, top_k=top_k, sources=sources) for query in queries
    ]
    chunks: list[RetrievedChunk] = []
    seen: set[tuple] = set()
    for rank in range(top_k):
        for results in result_lists:
            if (
                rank < len(results)
                and (key := (results[rank].source, results[rank].text)) not in seen
            ):
                seen.add(key)
                chunks.append(results[rank])
    chunks = chunks[:top_k]
    if min_score is None:
        return chunks
    relevant = [chunk for chunk in chunks if chunk.score >= min_score]
    if chunks and not relevant:
        logger.info("No chunk above min_score %.2f (best %.3f)", min_score, chunks[0].score)
    return relevant


def _finish(answer: str, chunks: list[RetrievedChunk]) -> RagAnswer:
    citations = extract_citations(answer, chunks)
    found = NOT_FOUND_MARKER not in answer
    grounded = found and bool(citations)
    if found and not grounded:
        logger.warning("Answer has no valid citations (possibly ungrounded): %.120s", answer)
    return RagAnswer(answer, citations, found=found, grounded=grounded, retrieved=chunks)


def _ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)


def _log_answer(
    question: str,
    chunks: list[RetrievedChunk],
    result: RagAnswer,
    retrieval_ms: int,
    llm_ms: int | None,
    usage: dict | None,
    follow_up: bool,
) -> None:
    """One summary line per answer: what you'd chart on a dashboard.
    The question text is NOT logged (it may contain personal details); only its length."""
    usage = usage or {}
    logger.info(
        "rag_answer",
        extra={
            "question_chars": len(question),
            "follow_up": follow_up,
            "chunks": len(chunks),
            "best_score": round(chunks[0].score, 3) if chunks else None,
            "found": result.found,
            "grounded": result.grounded,
            "citations": len(result.citations),
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,  # None = no LLM call (nothing relevant was found)
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
        },
    )


def answer_question(
    question: str,
    *,
    collection: Collection,
    embeddings: Embeddings,
    llm: BaseChatModel,
    top_k: int,
    sources: list[str] | None = None,
    min_score: float | None = None,
    history: list[dict[str, str]] | None = None,
) -> RagAnswer:
    started = time.perf_counter()
    queries = search_queries(question, history)
    chunks = _relevant_chunks(queries, collection, embeddings, top_k, sources, min_score)
    retrieval_ms = _ms(started)
    if not chunks:
        # Nothing relevant: answer honestly, without spending an LLM call.
        result = RagAnswer(NOT_FOUND_ANSWER, [], found=False, grounded=False, retrieved=[])
        _log_answer(question, chunks, result, retrieval_ms, None, None, bool(history))
        return result

    started = time.perf_counter()
    try:
        response = llm.invoke(build_messages(question, chunks, history))
    except Exception as error:  # any provider error: timeout, quota, network...
        logger.exception("llm_failed", extra={"llm_ms": _ms(started)})
        raise LLMUnavailableError(_user_message(error)) from error
    llm_ms = _ms(started)

    result = _finish(response.text.strip(), chunks)
    usage = getattr(response, "usage_metadata", None)
    _log_answer(question, chunks, result, retrieval_ms, llm_ms, usage, bool(history))
    return result


def stream_answer(
    question: str,
    *,
    collection: Collection,
    embeddings: Embeddings,
    llm: BaseChatModel,
    top_k: int,
    sources: list[str] | None = None,
    min_score: float | None = None,
    history: list[dict[str, str]] | None = None,
) -> Iterator[dict]:
    """Same flow as answer_question, but yields the answer piece by piece:

        {"type": "token", "text": "..."}                         many times
        {"type": "done", "citations": [...], "found", "grounded"}  once, at the end
        {"type": "error", "message": "..."}                       instead of "done" on failure

    Citations come last because we only know which [n] the answer used once it is complete.
    """
    started = time.perf_counter()
    queries = search_queries(question, history)
    chunks = _relevant_chunks(queries, collection, embeddings, top_k, sources, min_score)
    retrieval_ms = _ms(started)
    if not chunks:
        result = RagAnswer(NOT_FOUND_ANSWER, [], found=False, grounded=False, retrieved=[])
        _log_answer(question, chunks, result, retrieval_ms, None, None, bool(history))
        yield {"type": "token", "text": NOT_FOUND_ANSWER}
        yield {"type": "done", "citations": [], "found": False, "grounded": False}
        return

    started = time.perf_counter()
    full = None  # chunks added together: LangChain merges their text AND token usage
    try:
        for piece in llm.stream(build_messages(question, chunks, history)):
            full = piece if full is None else full + piece
            if piece.text:
                yield {"type": "token", "text": piece.text}
    except Exception as error:
        # The HTTP response has already started (status 200 was sent), so we can't
        # change the status code anymore: we tell the client with an "error" event.
        logger.exception("llm_failed", extra={"llm_ms": _ms(started)})
        yield {"type": "error", "message": _user_message(error)}
        return
    llm_ms = _ms(started)

    result = _finish(full.text.strip() if full else "", chunks)
    usage = getattr(full, "usage_metadata", None)
    _log_answer(question, chunks, result, retrieval_ms, llm_ms, usage, bool(history))
    yield {
        "type": "done",
        "citations": [asdict(citation) for citation in result.citations],
        "found": result.found,
        "grounded": result.grounded,
    }
