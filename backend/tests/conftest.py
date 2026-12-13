"""Shared test fixtures. pytest loads conftest.py automatically, so every test file
can ask for `index` or `client` as a parameter without importing anything."""

import uuid

import chromadb
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.api.chat import get_rag_service
from app.core.config import Settings
from app.main import create_app
from app.rag import RagService
from app.vectorstore import get_collection, replace_source_chunks

FAKE_EMBEDDINGS = DeterministicFakeEmbedding(size=16)
ANSWER = "Apply 2 weeks in advance [1]."


@pytest.fixture
def index():
    """An app whose RagService uses fakes: in-memory Chroma, fake embeddings, fake LLM."""
    # min_relevance_score=-1 disables the threshold: fake vectors have random similarity.
    settings = Settings(
        chroma_collection=f"test-{uuid.uuid4().hex[:8]}",
        embedding_model="fake",
        min_relevance_score=-1.0,
    )
    collection = get_collection(chromadb.EphemeralClient(), settings)
    doc = Document(
        page_content="Leave Policy > 3. How to Apply\nApply 2 weeks in advance.",
        metadata={"source": "02-leave-policy.pdf", "chunk_index": 0, "page": 2, "section": "3."},
    )
    replace_source_chunks(collection, "02-leave-policy.pdf", [doc], FAKE_EMBEDDINGS, 10)
    return settings, collection


def _client(settings, collection, llm) -> TestClient:
    service = RagService(
        settings=settings, collection=collection, embeddings=FAKE_EMBEDDINGS, llm=llm
    )
    app = create_app()
    # Dependency override: the endpoints receive our fake service instead of the real one.
    app.dependency_overrides[get_rag_service] = lambda: service
    return TestClient(app)  # used without `with`, so the real startup (Gemini) doesn't run


@pytest.fixture
def client(index):
    return _client(*index, llm=FakeListChatModel(responses=[ANSWER]))
