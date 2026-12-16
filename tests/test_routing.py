
import pytest

from src.agent.routing import detect_hr_domain


@pytest.mark.parametrize(
    "question",
    [
        "Where can I access my leave records?",
        "How do I submit a leave request?",
        "Explain the company sick leave policy.",
        "Who manages employee records?",
        "What is our paid vacation entitlement?",
        "What is the ANNUAL LEAVE policy?",
    ],
)
def test_hr_domain_detection(question):

    result = detect_hr_domain(question)

    assert result["requires_retrieval"] is True
    assert result["matched_phrases"]


@pytest.mark.parametrize(
    "question",
    [
        "Explain Python decorators.",
        "What is the capital of France?",
        "When does the train leave?",
        "Explain machine learning.",
        "How do I create a database?",
        "",
    ],
)
def test_no_explicit_hr_domain_match(question):

    result = detect_hr_domain(question)

    assert result["requires_retrieval"] is False
    assert result["matched_phrases"] == []
