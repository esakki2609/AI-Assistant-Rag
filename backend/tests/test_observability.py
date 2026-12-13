import json
import logging

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.core.logging import JsonFormatter, request_id_var
from tests.conftest import ANSWER, _client


def test_every_response_has_a_request_id(client):
    response = client.get("/health")

    assert len(response.headers["X-Request-ID"]) == 12


def test_request_id_from_caller_is_reused(client):
    # A proxy/load balancer may already have assigned an ID: keep it, so logs line up.
    response = client.get("/health", headers={"X-Request-ID": "lb-abc-123"})

    assert response.headers["X-Request-ID"] == "lb-abc-123"


def test_json_log_line_has_request_id_and_extra_fields():
    record = logging.makeLogRecord({"msg": "rag_answer", "levelname": "INFO", "llm_ms": 1234})
    token = request_id_var.set("req-1")
    try:
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert line["event"] == "rag_answer"
    assert line["request_id"] == "req-1"
    assert line["llm_ms"] == 1234


def test_answer_logs_timings_but_not_the_question(index, caplog):
    client = _client(*index, llm=FakeListChatModel(responses=[ANSWER]))
    question = "When do I apply? My employee id is 4711."

    with caplog.at_level(logging.INFO):
        client.post("/chat", json={"question": question})

    [record] = [r for r in caplog.records if r.getMessage() == "rag_answer"]
    assert record.found is True
    assert record.retrieval_ms >= 0 and record.llm_ms >= 0
    assert record.question_chars == len(question)
    assert "4711" not in caplog.text  # questions may contain personal data: never logged


def test_ready_reports_chunk_count(client):
    response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "vector_store": "up", "chunks": 1}


def test_ready_returns_503_when_vector_store_is_down(index):
    class BrokenCollection:
        def count(self):
            raise ConnectionError("Chroma is down")

    settings, _ = index
    client = _client(settings, BrokenCollection(), llm=FakeListChatModel(responses=[ANSWER]))

    response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json()["vector_store"] == "down"
