from typing import TypedDict
from langchain_core.documents import Document


class AgentState(TypedDict):
    original_question: str
    question: str
    documents: list[Document]
    generation: str
    sources: list[str]
    retry_count: int
    is_relevant: bool
    requires_retrieval: bool
