"""The full ingestion pipeline: load -> chunk -> embed -> store.

One function, called from a script today and from app startup later
(and from an upload endpoint, if we add one). One pipeline, many entry points.
"""

import logging
from collections import defaultdict

from chromadb.api.models.Collection import Collection
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.ingestion.chunker import split_documents
from app.ingestion.loader import load_directory
from app.vectorstore import replace_source_chunks

logger = logging.getLogger(__name__)


def ingest_directory(
    settings: Settings, collection: Collection, embeddings: Embeddings
) -> dict[str, int]:
    """Index every document in settings.documents_dir. Returns {file name: chunk count}."""
    documents = load_directory(settings.documents_dir)
    chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)

    # Group chunks by file, so each file is replaced as one unit.
    chunks_by_source: dict[str, list[Document]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_source[chunk.metadata["source"]].append(chunk)

    summary: dict[str, int] = {}
    for source, source_chunks in chunks_by_source.items():
        summary[source] = replace_source_chunks(
            collection, source, source_chunks, embeddings, settings.embedding_batch_size
        )
        logger.info("Indexed %s: %d chunks", source, summary[source])
    return summary
