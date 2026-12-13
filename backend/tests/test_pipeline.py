import uuid

import chromadb
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from app.core.config import Settings
from app.ingestion.pipeline import ingest_directory
from app.vectorstore import get_collection


class CountingEmbeddings(Embeddings):
    """Fake embeddings that count how many texts were sent: proves skipped files
    cause NO embedding calls (on the real API, every call uses free-tier quota)."""

    def __init__(self) -> None:
        self.fake = DeterministicFakeEmbedding(size=8)
        self.texts_embedded = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts_embedded += len(texts)
        return self.fake.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.fake.embed_query(text)


@pytest.fixture
def setup(tmp_path):
    (tmp_path / "leave.md").write_text("## Leave\nCasual leave is 12 days.", encoding="utf-8")
    (tmp_path / "travel.md").write_text("## Travel\nHotel limit is 6000.", encoding="utf-8")
    settings = Settings(
        documents_dir=tmp_path,
        chroma_collection=f"test-{uuid.uuid4().hex[:8]}",
        embedding_model="fake-model",
    )
    collection = get_collection(chromadb.EphemeralClient(), settings)
    return settings, collection, CountingEmbeddings()


def test_second_run_skips_unchanged_files(setup):
    settings, collection, embeddings = setup
    first = ingest_directory(settings, collection, embeddings)
    calls_after_first_run = embeddings.texts_embedded

    second = ingest_directory(settings, collection, embeddings)

    assert set(first.indexed) == {"leave.md", "travel.md"}
    assert second.indexed == {}
    assert sorted(second.skipped) == ["leave.md", "travel.md"]
    assert embeddings.texts_embedded == calls_after_first_run  # no new embedding calls


def test_changed_file_is_reindexed(setup):
    settings, collection, embeddings = setup
    ingest_directory(settings, collection, embeddings)

    (settings.documents_dir / "leave.md").write_text("## Leave\nCasual leave is 14 days.")
    report = ingest_directory(settings, collection, embeddings)

    assert list(report.indexed) == ["leave.md"]
    assert report.skipped == ["travel.md"]
    stored = collection.get(where={"source": "leave.md"})["documents"]
    assert "14 days" in stored[0]


def test_deleted_file_is_removed_from_index(setup):
    settings, collection, embeddings = setup
    ingest_directory(settings, collection, embeddings)

    (settings.documents_dir / "travel.md").unlink()
    report = ingest_directory(settings, collection, embeddings)

    assert report.removed == ["travel.md"]
    assert collection.get(where={"source": "travel.md"})["ids"] == []


def test_changed_chunk_settings_reindex_everything(setup):
    settings, collection, embeddings = setup
    ingest_directory(settings, collection, embeddings)

    new_settings = settings.model_copy(update={"chunk_size": 500})
    report = ingest_directory(new_settings, collection, embeddings)

    assert set(report.indexed) == {"leave.md", "travel.md"}


def test_force_reindexes_unchanged_files(setup):
    settings, collection, embeddings = setup
    ingest_directory(settings, collection, embeddings)

    report = ingest_directory(settings, collection, embeddings, force=True)

    assert set(report.indexed) == {"leave.md", "travel.md"}
    assert collection.count() == 2  # still no duplicates
