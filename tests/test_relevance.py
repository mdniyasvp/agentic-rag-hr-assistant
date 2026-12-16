
from langchain_core.documents import Document

from src.agent.relevance import (
    extract_terms,
    lexical_relevance,
)


def test_extract_terms():

    result = extract_terms(
        "What is the travel reimbursement limit?"
    )

    assert result == {
        "travel",
        "reimbursement",
        "limit",
    }


def test_strong_lexical_match():

    documents = [
        Document(
            page_content=(
                "Employees must provide receipts "
                "for travel reimbursement."
            )
        )
    ]

    result = lexical_relevance(
        "When must employees provide receipts "
        "for travel reimbursement?",
        documents,
    )

    assert result["is_relevant"] is True
    assert result["score"] == 1.0


def test_irrelevant_document():

    documents = [
        Document(
            page_content=(
                "Employees receive annual leave."
            )
        )
    ]

    result = lexical_relevance(
        "What is the travel reimbursement limit?",
        documents,
    )

    assert result["is_relevant"] is False


def test_empty_documents():

    result = lexical_relevance(
        "What is the travel reimbursement limit?",
        [],
    )

    assert result["is_relevant"] is False
    assert result["score"] == 0.0


def test_empty_question_terms():

    result = lexical_relevance(
        "What is it?",
        [Document(page_content="Company policy")],
    )

    assert result["is_relevant"] is False


def test_weak_match_requires_llm():

    documents = [
        Document(
            page_content="Employees receive leave."
        )
    ]

    result = lexical_relevance(
        "How much leave?",
        documents,
    )

    assert result["is_relevant"] is False


def test_matches_not_combined_across_documents():

    documents = [
        Document(page_content="Travel policy"),
        Document(page_content="Reimbursement policy"),
        Document(page_content="Spending limit"),
    ]

    result = lexical_relevance(
        "What is the travel reimbursement limit?",
        documents,
    )

    assert result["is_relevant"] is False

