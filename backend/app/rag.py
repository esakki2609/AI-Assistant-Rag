"""RagService: holds the long-lived pieces (Chroma collection, embeddings, LLM) and
offers the operations the API needs.

Why one object? These are expensive to create (connections, clients), so we build
them ONCE at startup and reuse them for every request. The API gets the service
through dependency injection, so tests can swap in a service built from fakes.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.core.config import Settings
from app.embeddings import get_embeddings
from app.generation.answer import RagAnswer, answer_question, stream_answer
from app.generation.llm import get_chat_model
from app.ingestion.chunker import title_from_filename
from app.ingestion.pipeline import IngestionReport, ingest_directory
from app.vectorstore import get_client, get_collection


@dataclass
class RagService:
    settings: Settings
    collection: Collection
    embeddings: Embeddings
    llm: BaseChatModel

    def answer(
        self, question: str, sources: list[str] | None = None, history: list[dict] | None = None
    ) -> RagAnswer:
        return answer_question(question, history=history, **self._common(sources))

    def stream(
        self, question: str, sources: list[str] | None = None, history: list[dict] | None = None
    ) -> Iterator[dict]:
        return stream_answer(question, history=history, **self._common(sources))

    def ingest(self) -> IngestionReport:
        return ingest_directory(self.settings, self.collection, self.embeddings)

    def list_documents(self) -> list[dict]:
        """One entry per indexed file, with its number of chunks."""
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        counts = Counter(metadata["source"] for metadata in metadatas)
        return [
            {"source": source, "title": title_from_filename(source), "chunks": count}
            for source, count in sorted(counts.items())
        ]

    def _common(self, sources: list[str] | None) -> dict:
        return {
            "collection": self.collection,
            "embeddings": self.embeddings,
            "llm": self.llm,
            "top_k": self.settings.top_k,
            "sources": sources,
            "min_score": self.settings.min_relevance_score,
        }


def build_rag_service(settings: Settings) -> RagService:
    return RagService(
        settings=settings,
        collection=get_collection(get_client(settings), settings),
        embeddings=get_embeddings(settings),
        llm=get_chat_model(settings),
    )
