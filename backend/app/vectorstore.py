"""Vector store (Chroma): saves chunk vectors + text + metadata, and searches them.

We compute embeddings ourselves (with Gemini) and hand Chroma the finished vectors.
Chroma would otherwise silently embed text with its own default model, and mixing
two embedding models makes search results meaningless.
"""

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings


class EmbeddingModelMismatchError(RuntimeError):
    """The collection was built with a different embedding model than configured."""


def get_client(settings: Settings) -> ClientAPI:
    if settings.chroma_mode == "http":
        return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    # Embedded mode: Chroma runs inside our process and stores files in a folder.
    return chromadb.PersistentClient(path=str(settings.chroma_path))


def get_collection(client: ClientAPI, settings: Settings) -> Collection:
    collection = client.get_or_create_collection(
        name=settings.chroma_collection,
        # Cosine similarity compares the DIRECTION of vectors (their meaning),
        # which is the standard choice for text embeddings.
        configuration={"hnsw": {"space": "cosine"}},
        # Remember which model built this collection...
        metadata={"embedding_model": settings.embedding_model},
        embedding_function=None,  # we always pass our own vectors
    )
    # ...and refuse to mix models: vectors from different models are not comparable.
    stored_model = (collection.metadata or {}).get("embedding_model")
    if stored_model != settings.embedding_model:
        raise EmbeddingModelMismatchError(
            f"Collection '{collection.name}' was built with '{stored_model}', but "
            f"EMBEDDING_MODEL is '{settings.embedding_model}'. Re-index the documents."
        )
    return collection


def chunk_id(chunk: Document) -> str:
    """Stable ID, e.g. '02-leave-policy.pdf::7'. Same chunk -> same ID on every run."""
    return f"{chunk.metadata['source']}::{chunk.metadata['chunk_index']}"


def get_stored_fingerprint(collection: Collection, source: str) -> str | None:
    """The fingerprint saved with a file's chunks last time, or None if not indexed."""
    result = collection.get(where={"source": source}, limit=1, include=["metadatas"])
    if not result["metadatas"]:
        return None
    return result["metadatas"][0].get("fingerprint")


def list_sources(collection: Collection) -> set[str]:
    """All file names that currently have chunks in the collection.
    (Reads every chunk's metadata: fine for a few thousand chunks. At larger scale
    we would keep a separate table of indexed files instead.)"""
    metadatas = collection.get(include=["metadatas"])["metadatas"] or []
    return {metadata["source"] for metadata in metadatas}


def delete_source(collection: Collection, source: str) -> None:
    collection.delete(where={"source": source})


def replace_source_chunks(
    collection: Collection,
    source: str,
    chunks: list[Document],
    embeddings: Embeddings,
    batch_size: int,
) -> int:
    """Store all chunks of ONE file, replacing whatever that file had before.

    Deleting first means an edited file that now has fewer chunks leaves no stale
    chunks behind. Returns the number of chunks stored.
    """
    delete_source(collection, source)

    # Embed in batches: fewer API calls, and we stay inside the free-tier rate limits.
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk.page_content for chunk in batch]
        collection.add(
            ids=[chunk_id(chunk) for chunk in batch],
            embeddings=embeddings.embed_documents(texts),
            documents=texts,
            metadatas=[chunk.metadata for chunk in batch],
        )
    return len(chunks)
