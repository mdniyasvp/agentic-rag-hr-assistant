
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

    class FakeRelevanceGrader:
        def invoke(self, messages):
            return nodes.RelevanceDecision(
                is_relevant=True,
                reason="Context contains the annual leave entitlement.",
            )

    monkeypatch.setattr(
        nodes,
        "relevance_grader",
        FakeRelevanceGrader(),
    )

    state = {
        "original_question": (
            "How many annual leave days do employees receive?"
        ),
        "question": "Annual leave entitlement",
        "documents": [
            Document(
                page_content="Employees receive 24 annual leave days.",
                metadata={"source": "leave_policy.txt"},
            )
        ],
    }
    monkeypatch.setattr(
        nodes,
        "lexical_relevance",
        lambda question, documents: {
            "is_relevant": False,
            "score": 0.0,
            "matched_terms": [],
            "source": None,
        },
    )

    result = nodes.evaluate_documents(state)

    assert result["is_relevant"] is True




def test_evaluate_documents_not_relevant(monkeypatch):

    class FakeRelevanceGrader:
        def invoke(self, messages):
            return nodes.RelevanceDecision(
                is_relevant=False,
                reason="Context does not discuss stock options.",
            )

    monkeypatch.setattr(
        nodes,
        "relevance_grader",
        FakeRelevanceGrader(),
    )

    state = {
        "original_question": (
            "What is the employee stock options policy?"
        ),
        "question": "Employee stock options",
        "documents": [
            Document(
                page_content="Employees receive 24 annual leave days.",
                metadata={"source": "leave_policy.txt"},
            )
        ],
    }
    monkeypatch.setattr(
        nodes,
        "lexical_relevance",
        lambda question, documents: {
            "is_relevant": False,
            "score": 0.0,
            "matched_terms": [],
            "source": None,
        },
    )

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


def test_evaluate_documents_empty_context(monkeypatch):

    class UnexpectedGrader:
        def invoke(self, messages):
            raise AssertionError(
                "LLM should not be called for empty documents"
            )

    monkeypatch.setattr(
        nodes,
        "relevance_grader",
        UnexpectedGrader(),
    )

    state = {
        "original_question": "What is the sick leave policy?",
        "question": "Sick leave policy",
        "documents": [],
    }

    result = nodes.evaluate_documents(state)

    assert result["is_relevant"] is False


def test_evaluate_documents_uses_original_question(monkeypatch):

    original_question = (
        "When is a medical certificate required for sick leave?"
    )

    rewritten_question = "Medical certificate policy"

    class FakeRelevanceGrader:
        def invoke(self, messages):

            prompt = "\n".join(
                message.content
                for message in messages
            )

            assert original_question in prompt
            assert rewritten_question not in prompt

            return nodes.RelevanceDecision(
                is_relevant=True,
                reason="Context contains medical certificate rules.",
            )

    monkeypatch.setattr(
        nodes,
        "relevance_grader",
        FakeRelevanceGrader(),
    )

    state = {
        "original_question": original_question,
        "question": rewritten_question,
        "documents": [
            Document(
                page_content=(
                    "A medical certificate is required for sick "
                    "leave lasting more than 2 consecutive working days."
                ),
                metadata={"source": "leave_policy.txt"},
            )
        ],
    }
    monkeypatch.setattr(
        nodes,
        "lexical_relevance",
        lambda question, documents: {
            "is_relevant": False,
            "score": 0.0,
            "matched_terms": [],
            "source": None,
        },
    )

    result = nodes.evaluate_documents(state)

    assert result["is_relevant"] is True


def test_analyze_query_hr_fast_path(monkeypatch):

    class UnexpectedLLM:
        def invoke(self, messages):
            raise AssertionError(
                "LLM should not be called for "
                "an explicit HR-domain match"
            )

    monkeypatch.setattr(
        nodes,
        "llm",
        UnexpectedLLM(),
    )

    state = {
        "question": "Where are employee leave records stored?"
    }

    result = nodes.analyze_query(state)

    assert result["requires_retrieval"] is True


def test_evaluate_documents_lexical_fast_path(monkeypatch):

    class UnexpectedGrader:

        def invoke(self, messages):

            raise AssertionError(
                "LLM grader must not be called "
                "when lexical relevance is strong"
            )

    monkeypatch.setattr(
        nodes,
        "relevance_grader",
        UnexpectedGrader(),
    )

    state = {
        "original_question": (
            "What is the travel reimbursement limit?"
        ),
        "question": (
            "What is the travel reimbursement limit?"
        ),
        "documents": [
            Document(
                page_content=(
                    "The travel reimbursement limit "
                    "is 5000 rupees per month."
                ),
                metadata={
                    "source": "travel_policy.txt"
                },
            )
        ],
    }

    result = nodes.evaluate_documents(state)

    assert result["is_relevant"] is True
