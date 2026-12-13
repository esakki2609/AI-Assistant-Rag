import uuid

import chromadb
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.core.config import Settings
from app.vectorstore import (
    EmbeddingModelMismatchError,
    get_collection,
    replace_source_chunks,
)

# Fake embeddings: same text -> same vector, no API calls, no cost, no network.
FAKE_EMBEDDINGS = DeterministicFakeEmbedding(size=8)


@pytest.fixture
def client():
    # In-memory Chroma: nothing is written to disk.
    return chromadb.EphemeralClient()


def _settings(model: str = "fake-model") -> Settings:
    # A unique collection name per test keeps tests independent of each other.
    return Settings(chroma_collection=f"test-{uuid.uuid4().hex[:8]}", embedding_model=model)


def _chunks(source: str, count: int) -> list[Document]:
    return [
        Document(
            page_content=f"chunk {i} of {source}",
            metadata={"source": source, "chunk_index": i, "page": 1},
        )
        for i in range(count)
    ]


def test_chunks_are_stored_with_stable_ids_and_metadata(client):
    collection = get_collection(client, _settings())

    replace_source_chunks(collection, "leave.pdf", _chunks("leave.pdf", 3), FAKE_EMBEDDINGS, 2)

    stored = collection.get(ids=["leave.pdf::0", "leave.pdf::2"])
    assert stored["ids"] == ["leave.pdf::0", "leave.pdf::2"]
    assert stored["metadatas"][0]["page"] == 1
    assert collection.count() == 3


def test_reindexing_a_file_replaces_its_old_chunks(client):
    collection = get_collection(client, _settings())
    replace_source_chunks(collection, "leave.pdf", _chunks("leave.pdf", 3), FAKE_EMBEDDINGS, 50)
    replace_source_chunks(collection, "travel.pdf", _chunks("travel.pdf", 2), FAKE_EMBEDDINGS, 50)

    # The leave policy was edited and now has only 1 chunk.
    replace_source_chunks(collection, "leave.pdf", _chunks("leave.pdf", 1), FAKE_EMBEDDINGS, 50)

    assert collection.count() == 3  # 1 leave + 2 travel: no duplicates, no stale chunks
    assert len(collection.get(where={"source": "leave.pdf"})["ids"]) == 1


def test_switching_embedding_model_is_refused(client):
    settings = _settings(model="model-a")
    get_collection(client, settings)

    other_model = settings.model_copy(update={"embedding_model": "model-b"})
    with pytest.raises(EmbeddingModelMismatchError):
        get_collection(client, other_model)
