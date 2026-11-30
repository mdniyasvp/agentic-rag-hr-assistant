
from types import SimpleNamespace

from src.agent import nodes

from langchain_core.documents import Document


def test_retrieve_documents(monkeypatch):
    # Arrange: create fake documents.
    fake_documents = [
        (
            Document(
                page_content="Employees receive 24 annual leave days.",
                metadata={"source": "leave_policy.txt"},
            ),
            0.25,
        ),
        (
            Document(
                page_content="Annual leave accrues at 2 days per month.",
                metadata={"source": "leave_policy.txt"},
            ),
            0.35,
        ),
    ]

    # Replace the real retrieval function.
    monkeypatch.setattr(
        nodes,
        "retrieve_documents",
        lambda query, k: fake_documents,
    )

    state = {
        "question": "How many annual leave days do employees receive?"
    }

    # Act
    result = nodes.retrieve(state)

    # Assert
    assert len(result["documents"]) == 2
    assert result["documents"][0].page_content == (
        "Employees receive 24 annual leave days."
    )
    assert result["documents"][0].metadata["source"] == "leave_policy.txt"


def test_evaluate_documents_relevant(monkeypatch):
    monkeypatch.setattr(nodes, "llm", FakeLLM("YES"))

    state = {
        "question": "How many annual leave days do employees receive?",
        "documents": [
            Document(
                page_content="Employees receive 24 annual leave days.",
                metadata={"source": "leave_policy.txt"},
            )
        ],
    }

    result = nodes.evaluate_documents(state)

    assert result["is_relevant"] is True


def test_evaluate_documents_not_relevant(monkeypatch):
    monkeypatch.setattr(nodes, "llm", FakeLLM("NO"))

    state = {
        "question": "What is the employee stock options policy?",
        "documents": [
            Document(
                page_content="Employees receive 24 annual leave days.",
                metadata={"source": "leave_policy.txt"},
            )
        ],
    }

    result = nodes.evaluate_documents(state)

    assert result["is_relevant"] is False


def test_rewrite_query(monkeypatch):
    rewritten_question = "What is the annual paid leave entitlement?"

    monkeypatch.setattr(
        nodes,
        "llm",
        FakeLLM(rewritten_question),
    )

    state = {
        "original_question": "How many days off do employees get?",
        "question": "How many days off do employees get?",
        "retry_count": 0,
    }

    result = nodes.rewrite_query(state)

    assert result["question"] == rewritten_question
    assert result["retry_count"] == 1


def test_generate_answer_with_sources(monkeypatch):
    expected_answer = (
        "All full-time employees receive 24 days of annual paid leave."
    )

    monkeypatch.setattr(
        nodes,
        "llm",
        FakeLLM(expected_answer),
    )

    state = {
        "original_question": "How many annual leave days do employees receive?",
        "documents": [
            Document(
                page_content="Full-time employees receive 24 days of annual paid leave.",
                metadata={"source": "leave_policy.txt"},
            )
        ],
    }

    result = nodes.generate(state)

    assert result["generation"] == expected_answer
    assert result["sources"] == ["leave_policy.txt"]


class FakeLLM:
    """A predictable replacement for the real Ollama model."""

    def __init__(self, response):
        self.response = response

    def invoke(self, messages):
        return SimpleNamespace(content=self.response)


def test_analyze_query_requires_retrieval(monkeypatch):
    # Arrange: simulate the LLM classifying this as an HR question.
    monkeypatch.setattr(nodes, "llm", FakeLLM("YES"))

    state = {
        "question": "How many annual leave days do employees receive?"
    }

    # Act
    result = nodes.analyze_query(state)

    # Assert
    assert result["requires_retrieval"] is True


def test_analyze_query_skips_retrieval(monkeypatch):
    # Arrange: simulate the LLM classifying this as a general question.
    monkeypatch.setattr(nodes, "llm", FakeLLM("NO"))

    state = {
        "question": "What is the capital of France?"
    }

    # Act
    result = nodes.analyze_query(state)

    # Assert
    assert result["requires_retrieval"] is False
