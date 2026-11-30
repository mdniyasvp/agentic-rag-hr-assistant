
from langgraph.graph import StateGraph, START, END

from src.agent.state import AgentState
from src.agent.nodes import (
    analyze_query,
    retrieve,
    evaluate_documents,
    rewrite_query,
    generate,
    general_answer,
    no_relevant_documents,
)


MAX_RETRIES = 2


def route_query(state: AgentState) -> str:
    """Choose whether document retrieval is necessary."""

    if state["requires_retrieval"]:
        return "retrieve"

    return "general_answer"


def route_documents(state: AgentState) -> str:
    """Decide whether to generate, retry, or return a fallback."""

    if state["is_relevant"]:
        return "generate"

    if state["retry_count"] < MAX_RETRIES:
        return "rewrite_query"

    return "no_relevant_documents"


def build_graph():
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("analyze_query", analyze_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("evaluate_documents", evaluate_documents)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("generate", generate)
    workflow.add_node("general_answer", general_answer)
    workflow.add_node(
        "no_relevant_documents",
        no_relevant_documents,
    )

    # Starting point
    workflow.add_edge(START, "analyze_query")

    # Query routing
    workflow.add_conditional_edges(
        "analyze_query",
        route_query,
        {
            "retrieve": "retrieve",
            "general_answer": "general_answer",
        },
    )

    # Retrieval and evaluation
    workflow.add_edge("retrieve", "evaluate_documents")

    workflow.add_conditional_edges(
        "evaluate_documents",
        route_documents,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "no_relevant_documents": "no_relevant_documents",
        },
    )

    # Retry
    workflow.add_edge("rewrite_query", "retrieve")

    # Endpoints
    workflow.add_edge("generate", END)
    workflow.add_edge("general_answer", END)
    workflow.add_edge("no_relevant_documents", END)

    return workflow.compile()
