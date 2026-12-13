import uuid

import chromadb
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.core.config import Settings
from app.retrieval.retriever import retrieve
from app.vectorstore import get_collection, replace_source_chunks

# Same text -> same vector. So searching for a chunk's exact text must return it first.
FAKE = DeterministicFakeEmbedding(size=16)

CHUNKS = {
    "leave.pdf": ["Leave Policy\nCasual leave is 12 days.", "Leave Policy\nSick leave is 10 days."],
    "travel.pdf": ["Travel Policy\nMumbai hotel limit is INR 6,000."],
}


@pytest.fixture
def collection():
    settings = Settings(chroma_collection=f"test-{uuid.uuid4().hex[:8]}", embedding_model="fake")
    collection = get_collection(chromadb.EphemeralClient(), settings)
    for source, texts in CHUNKS.items():
        docs = [
            Document(
                page_content=text,
                metadata={"source": source, "chunk_index": i, "page": 1, "section": "S"},
            )
            for i, text in enumerate(texts)
        ]
        replace_source_chunks(collection, source, docs, FAKE, batch_size=10)
    return collection


def test_best_match_comes_first_with_its_metadata(collection):
    results = retrieve("Leave Policy\nSick leave is 10 days.", collection, FAKE, top_k=2)

    assert results[0].text == "Leave Policy\nSick leave is 10 days."
    assert results[0].score == pytest.approx(1.0, abs=1e-3)  # identical text
    assert (results[0].source, results[0].page, results[0].section) == ("leave.pdf", 1, "S")
    assert results[0].score >= results[1].score  # sorted best first


def test_top_k_limits_the_number_of_results(collection):
    assert len(retrieve("anything", collection, FAKE, top_k=2)) == 2


def test_source_filter_only_searches_selected_files(collection):
    results = retrieve("Casual leave", collection, FAKE, top_k=5, sources=["travel.pdf"])

    assert [r.source for r in results] == ["travel.pdf"]
