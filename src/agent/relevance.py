
import re

from langchain_core.documents import Document


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was",
    "were", "be", "been", "being", "do",
    "does", "did", "can", "could", "should",
    "would", "will", "shall", "may", "must",
    "what", "when", "where", "who", "which",
    "why", "how", "many", "much", "of",
    "to", "for", "in", "on", "at", "by",
    "from", "with", "and", "or", "if",
    "it", "its", "this", "that", "these",
    "those", "as", "have", "has", "had",
    "i", "you", "we", "they", "their",
    "our", "your",
}


def extract_terms(text: str) -> set[str]:
    """Extract meaningful lexical terms."""

    tokens = re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )

    return {
        token
        for token in tokens
        if token not in STOP_WORDS
        and len(token) > 1
    }


def lexical_relevance(
    question: str,
    documents: list[Document],
    threshold: float = 0.80,
    min_matches: int = 3,
) -> dict:
    """Find the strongest lexical match."""

    question_terms = extract_terms(question)

    best_score = 0.0
    best_matches = set()
    best_source = None

    if question_terms:

        for document in documents:

            document_terms = extract_terms(
                document.page_content
            )

            matches = (
                question_terms & document_terms
            )

            score = (
                len(matches) / len(question_terms)
            )

            if score > best_score:

                best_score = score
                best_matches = matches

                best_source = document.metadata.get(
                    "source",
                    "Unknown",
                )

    is_relevant = (
        best_score >= threshold
        and len(best_matches) >= min_matches
    )

    return {
        "is_relevant": is_relevant,
        "score": round(best_score, 4),
        "matched_terms": sorted(best_matches),
        "question_terms": sorted(question_terms),
        "source": best_source,
    }

