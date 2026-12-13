"""The full ingestion pipeline: load -> chunk -> embed -> store.

One function, called from a script today and from app startup later
(and from an upload endpoint, if we add one). One pipeline, many entry points.

It is incremental and idempotent: running it twice in a row does no extra work and
gives the same result. Unchanged files are skipped, changed files are re-indexed,
and deleted files are removed from the index.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from chromadb.api.models.Collection import Collection
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.ingestion.chunker import split_documents
from app.ingestion.loader import list_supported_files, load_file
from app.vectorstore import (
    delete_source,
    get_stored_fingerprint,
    list_sources,
    replace_source_chunks,
)

logger = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    indexed: dict[str, int] = field(default_factory=dict)  # file -> number of chunks
    skipped: list[str] = field(default_factory=list)  # unchanged files
    removed: list[str] = field(default_factory=list)  # files deleted from the folder


def file_fingerprint(path: Path, settings: Settings) -> str:
    """SHA-256 of the file's bytes PLUS the chunk settings.

    Same file + same settings -> same fingerprint -> nothing to do.
    The chunk settings are included because changing them changes the chunks
    even when the file itself did not change.
    """
    digest = hashlib.sha256(path.read_bytes())
    digest.update(f"|size={settings.chunk_size}|overlap={settings.chunk_overlap}".encode())
    return digest.hexdigest()


def ingest_directory(
    settings: Settings,
    collection: Collection,
    embeddings: Embeddings,
    force: bool = False,
) -> IngestionReport:
    """Index settings.documents_dir. force=True re-indexes every file."""
    report = IngestionReport()
    files = list_supported_files(settings.documents_dir)

    for path in files:
        fingerprint = file_fingerprint(path, settings)
        if not force and get_stored_fingerprint(collection, path.name) == fingerprint:
            report.skipped.append(path.name)  # unchanged: no loading, no embedding calls
            continue

        chunks = split_documents(load_file(path), settings.chunk_size, settings.chunk_overlap)
        for chunk in chunks:
            chunk.metadata["fingerprint"] = fingerprint  # saved with every chunk
        report.indexed[path.name] = replace_source_chunks(
            collection, path.name, chunks, embeddings, settings.embedding_batch_size
        )
        logger.info("Indexed %s: %d chunks", path.name, report.indexed[path.name])

    # A file removed from the folder must also disappear from the search index.
    current_names = {path.name for path in files}
    for source in sorted(list_sources(collection) - current_names):
        delete_source(collection, source)
        report.removed.append(source)
        logger.info("Removed %s (file no longer exists)", source)

    return report
