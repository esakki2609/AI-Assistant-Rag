import json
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
def client():
    """An app whose RagService uses fakes: in-memory Chroma, fake embeddings, fake LLM."""
    settings = Settings(chroma_collection=f"test-{uuid.uuid4().hex[:8]}", embedding_model="fake")
    collection = get_collection(chromadb.EphemeralClient(), settings)
    doc = Document(
        page_content="Leave Policy > 3. How to Apply\nApply 2 weeks in advance.",
        metadata={"source": "02-leave-policy.pdf", "chunk_index": 0, "page": 2, "section": "3."},
    )
    replace_source_chunks(collection, "02-leave-policy.pdf", [doc], FAKE_EMBEDDINGS, 10)
    service = RagService(
        settings=settings,
        collection=collection,
        embeddings=FAKE_EMBEDDINGS,
        llm=FakeListChatModel(responses=[ANSWER]),
    )

    app = create_app()
    # Dependency override: the endpoints receive our fake service instead of the real one.
    app.dependency_overrides[get_rag_service] = lambda: service
    return TestClient(app)  # used without `with`, so the real startup (Gemini) doesn't run


def test_chat_returns_answer_and_citations(client):
    response = client.post("/chat", json={"question": "When do I apply?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == ANSWER
    assert body["citations"][0]["source"] == "02-leave-policy.pdf"
    assert body["citations"][0]["page"] == 2


def test_chat_stream_sends_tokens_then_citations(client):
    response = client.post("/chat/stream", json={"question": "When do I apply?"})

    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == ANSWER  # the pieces join back into the full answer
    assert events[-1]["type"] == "done"
    assert events[-1]["citations"][0]["source"] == "02-leave-policy.pdf"


@pytest.mark.parametrize(
    "payload",
    [
        {},  # question missing
        {"question": ""},  # empty
        {"question": "   "},  # only spaces
        {"question": "x" * 1001},  # too long
    ],
)
def test_invalid_questions_are_rejected(client, payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_documents_lists_indexed_files(client):
    response = client.get("/documents")

    assert response.json() == [
        {"source": "02-leave-policy.pdf", "title": "Leave Policy", "chunks": 1}
    ]
