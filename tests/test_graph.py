
from langchain_core.documents import Document

from src.agent import graph


def test_graph_hr_question(monkeypatch):
    def fake_analyze(state):
        return {"requires_retrieval": True}

    def fake_retrieve(state):
        return {
            "documents": [
                Document(
                    page_content="Employees receive 24 annual leave days.",
                    metadata={"source": "leave_policy.txt"},
                )
            ]
        }

    def fake_evaluate(state):
        return {"is_relevant": True}

    def fake_generate(state):
        return {
            "generation": "Employees receive 24 annual leave days.",
            "sources": ["leave_policy.txt"],
        }

    monkeypatch.setattr(graph, "analyze_query", fake_analyze)
    monkeypatch.setattr(graph, "retrieve", fake_retrieve)
    monkeypatch.setattr(graph, "evaluate_documents", fake_evaluate)
    monkeypatch.setattr(graph, "generate", fake_generate)

    app = graph.build_graph()

    initial_state = {
        "original_question": "How many annual leave days?",
        "question": "How many annual leave days?",
        "documents": [],
        "generation": "",
        "sources": [],
        "retry_count": 0,
        "is_relevant": False,
        "requires_retrieval": False,
    }

    result = app.invoke(initial_state)

    assert result["generation"] == (
        "Employees receive 24 annual leave days."
    )
    assert result["sources"] == ["leave_policy.txt"]
    assert result["retry_count"] == 0


def test_graph_general_question(monkeypatch):
    def fake_analyze(state):
        return {"requires_retrieval": False}

    def fake_general_answer(state):
        return {
            "generation": "Paris is the capital of France.",
            "sources": [],
        }

    def unexpected_retrieval(state):
        raise AssertionError("Retrieval should not run!")

    monkeypatch.setattr(graph, "analyze_query", fake_analyze)
    monkeypatch.setattr(graph, "general_answer", fake_general_answer)
    monkeypatch.setattr(graph, "retrieve", unexpected_retrieval)

    app = graph.build_graph()

    initial_state = {
        "original_question": "What is the capital of France?",
        "question": "What is the capital of France?",
        "documents": [],
        "generation": "",
        "sources": [],
        "retry_count": 0,
        "is_relevant": False,
        "requires_retrieval": False,
    }

    result = app.invoke(initial_state)

    assert result["generation"] == "Paris is the capital of France."
    assert result["sources"] == []

