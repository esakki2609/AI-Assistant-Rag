"""The RAG answer flow: retrieve -> build prompt -> LLM -> answer + citations."""

import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass

from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.generation.prompt import NOT_FOUND_ANSWER, build_messages
from app.retrieval.retriever import RetrievedChunk, retrieve

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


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
    retrieved: list[RetrievedChunk]  # everything retrieved (useful for debugging)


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


def answer_question(
    question: str,
    *,
    collection: Collection,
    embeddings: Embeddings,
    llm: BaseChatModel,
    top_k: int,
    sources: list[str] | None = None,
) -> RagAnswer:
    chunks = retrieve(question, collection, embeddings, top_k=top_k, sources=sources)
    if not chunks:
        # Nothing indexed (or nothing in the selected files): don't call the LLM at all.
        return RagAnswer(answer=NOT_FOUND_ANSWER, citations=[], retrieved=[])

    response = llm.invoke(build_messages(question, chunks))
    answer = response.text.strip()
    return RagAnswer(answer=answer, citations=extract_citations(answer, chunks), retrieved=chunks)


def stream_answer(
    question: str,
    *,
    collection: Collection,
    embeddings: Embeddings,
    llm: BaseChatModel,
    top_k: int,
    sources: list[str] | None = None,
) -> Iterator[dict]:
    """Same flow as answer_question, but yields the answer piece by piece:

        {"type": "token", "text": "..."}       many times, as the LLM writes
        {"type": "done", "citations": [...]}   once, at the end

    Citations come last because we only know which [n] the answer used once it is complete.
    """
    chunks = retrieve(question, collection, embeddings, top_k=top_k, sources=sources)
    if not chunks:
        yield {"type": "token", "text": NOT_FOUND_ANSWER}
        yield {"type": "done", "citations": []}
        return

    parts: list[str] = []
    for piece in llm.stream(build_messages(question, chunks)):
        if piece.text:
            parts.append(piece.text)
            yield {"type": "token", "text": piece.text}

    citations = extract_citations("".join(parts), chunks)
    yield {"type": "done", "citations": [asdict(citation) for citation in citations]}
