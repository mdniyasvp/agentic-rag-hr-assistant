
from src.agent.state import AgentState


def test_agent_state_initialization():
    state: AgentState = {
        "original_question": "How many annual leave days?",
        "question": "How many annual leave days?",
        "documents": [],
        "generation": "",
        "sources": [],
        "retry_count": 0,
        "is_relevant": False,
        "requires_retrieval": True,
    }

    assert state["question"] == "How many annual leave days?"
    assert state["sources"] == []
    assert state["retry_count"] == 0
    assert state["requires_retrieval"] is True

