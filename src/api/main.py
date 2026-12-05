
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agent.graph import build_graph


# Initialize FastAPI
app = FastAPI(
    title="Agentic RAG HR Assistant",
    description=(
        "An HR assistant powered by LangGraph, "
        "ChromaDB or Pinecone, and Ollama."
    ),
    version="1.0.0",
)


# Build the LangGraph application
agent = build_graph()


# Request model
class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Question to ask the HR assistant",
    )


# Response model
class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    retries: int


# Health check endpoint
@app.get("/")
def root():
    return {
        "message": "Agentic RAG HR Assistant API is running"
    }


# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    initial_state = {
        "original_question": request.question,
        "question": request.question,
        "documents": [],
	"sources": [],
        "generation": "",
        "retry_count": 0,
        "is_relevant": False,
        "requires_retrieval": False,
    }

    result = agent.invoke(initial_state)

    return ChatResponse(
        question=request.question,
        answer=result["generation"],
	sources=result.get("sources", []),
        retries=result["retry_count"],
    )
