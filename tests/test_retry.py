
from src.agent import graph


def test_retry_loop_stops_after_max_retries(monkeypatch):
    retrieval_calls = {"count": 0}
    rewrite_calls = {"count": 0}

    def fake_analyze(state):
        return {"requires_retrieval": True}

    def fake_retrieve(state):
        retrieval_calls["count"] += 1
        return {"documents": []}

    def fake_evaluate(state):
        return {"is_relevant": False}

    def fake_rewrite(state):
        rewrite_calls["count"] += 1
        return {
            "question": f"Rewritten question {rewrite_calls['count']}",
            "retry_count": state["retry_count"] + 1,
        }

    def fake_fallback(state):
        return {
            "generation": "I could not find sufficiently relevant information.",
            "sources": [],
        }

    monkeypatch.setattr(graph, "analyze_query", fake_analyze)
    monkeypatch.setattr(graph, "retrieve", fake_retrieve)
    monkeypatch.setattr(graph, "evaluate_documents", fake_evaluate)
    monkeypatch.setattr(graph, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(graph, "no_relevant_documents", fake_fallback)

    app = graph.build_graph()

    initial_state = {
        "original_question": "What is the stock options policy?",
        "question": "What is the stock options policy?",
        "documents": [],
        "generation": "",
        "sources": [],
        "retry_count": 0,
        "is_relevant": False,
        "requires_retrieval": False,
    }

    result = app.invoke(initial_state)

    assert result["retry_count"] == graph.MAX_RETRIES
    assert rewrite_calls["count"] == graph.MAX_RETRIES
    assert retrieval_calls["count"] == graph.MAX_RETRIES + 1
    assert result["generation"] == (
        "I could not find sufficiently relevant information."
    )
    assert result["sources"] == []

