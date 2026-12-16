
import re


HR_DOMAIN_PHRASES = (
    "annual leave",
    "sick leave",
    "casual leave",
    "maternity leave",
    "paternity leave",
    "paid leave",
    "leave policy",
    "leave policies",
    "leave balance",
    "leave balances",
    "leave history",
    "leave records",
    "leave requests",
    "leave request",
    "leave approval",
    "employee records",
    "hr records",
    "hr policy",
    "hr policies",
    "employee benefits",
    "company benefits",
    "paid vacation",
)


def detect_hr_domain(question: str) -> dict:
    """Detect explicit HR-domain phrases."""

    normalized = " ".join(
        re.findall(
            r"[a-z0-9]+",
            question.lower(),
        )
    )

    matched_phrases = [
        phrase
        for phrase in HR_DOMAIN_PHRASES
        if re.search(
            rf"\b{re.escape(phrase)}\b",
            normalized,
        )
    ]

    return {
        "requires_retrieval": bool(matched_phrases),
        "matched_phrases": matched_phrases,
    }
