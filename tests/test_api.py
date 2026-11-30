
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Agentic RAG HR Assistant API is running"
    }


def test_chat_endpoint(monkeypatch):
    def mock_invoke(state):
        return {
            **state,
            "sources": ["leave_policy.txt"],
            "generation": "Employees receive 24 days of annual leave.",
            "retry_count": 0,
        }

    monkeypatch.setattr(
        "src.api.main.agent.invoke",
        mock_invoke,
    )

    response = client.post(
        "/chat",
        json={
            "question": "How many annual leave days do employees receive?"
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["sources"] == ["leave_policy.txt"]
    assert data["answer"] == "Employees receive 24 days of annual leave."
    assert data["retries"] == 0


def test_chat_validation():
    response = client.post(
        "/chat",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_chat_response_without_sources(monkeypatch):
    def mock_invoke(state):
        return {
            **state,
            "generation": "The capital of France is Paris.",
            "sources": [],
            "retry_count": 0,
        }

    monkeypatch.setattr(
        "src.api.main.agent.invoke",
        mock_invoke,
    )

    response = client.post(
        "/chat",
        json={"question": "What is the capital of France?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "The capital of France is Paris."
    assert response.json()["sources"] == []
