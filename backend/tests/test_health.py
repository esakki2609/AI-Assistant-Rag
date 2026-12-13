from fastapi.testclient import TestClient

from app.main import create_app


def test_health_returns_ok():
    # TestClient calls the API in-process: no server, no network, fast.
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
