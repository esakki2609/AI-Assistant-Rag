"""Retrieval: question -> the most relevant chunks from Chroma.

This is the "R" in RAG. The quality of the final answer depends mostly on this step:
the LLM can only answer from the chunks we give it here.
"""

from dataclasses import dataclass

from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings


@dataclass
class RetrievedChunk:
    text: str
    source: str  # file name, e.g. "02-leave-policy.pdf"
    page: int | None  # None for Markdown files
    section: str | None  # e.g. "3. How to Apply for Leave"
    score: float  # similarity: 1.0 = same meaning, lower = less related


def retrieve(
    question: str,
    collection: Collection,
    embeddings: Embeddings,
    top_k: int,
    sources: list[str] | None = None,
) -> list[RetrievedChunk]:
    """Return up to top_k chunks, most similar first.

    sources: optional list of file names to search in ("only the Leave Policy").
    """
    # Embed the question with the SAME model as the chunks (as a "query" task type).
    query_vector = embeddings.embed_query(question)

    # Metadata filter: Chroma only compares against chunks whose source is in the list.
    where = {"source": {"$in": sources}} if sources else None

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma returns one list per query; we sent one query, so we take index [0].
    chunks = []
    for text, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0], strict=True
    ):
        chunks.append(
            RetrievedChunk(
                text=text,
                source=metadata["source"],
                page=metadata.get("page"),
                section=metadata.get("section"),
                score=round(1 - distance, 4),  # cosine distance -> similarity
            )
        )
    return chunks
