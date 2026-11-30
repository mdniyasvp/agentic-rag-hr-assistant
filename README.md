

\# Agentic RAG HR Assistant



An Agentic Retrieval-Augmented Generation (RAG) application that answers HR policy questions using LangGraph, LangChain, ChromaDB, Sentence Transformers, Ollama, and FastAPI.



\## Features



\- Document ingestion and text chunking

\- Semantic embeddings using Sentence Transformers

\- Persistent vector storage with ChromaDB

\- Intelligent query classification

\- Context relevance evaluation

\- Query rewriting and retrieval retries

\- LLM-based answer generation

\- Source attribution

\- LangGraph conditional workflows

\- FastAPI REST API

\- Automated tests with pytest



\## Architecture



1\. Load HR policy documents.

2\. Split documents into manageable chunks.

3\. Generate embeddings and store them in ChromaDB.

4\. Classify incoming questions.

5\. Retrieve relevant documents when necessary.

6\. Evaluate document relevance.

7\. Rewrite queries and retry when retrieval is unsuccessful.

8\. Generate answers using the retrieved context.

9\. Return answers and source information through FastAPI.



\## Tech Stack



\- Python 3.11

\- LangChain

\- LangGraph

\- ChromaDB

\- Sentence Transformers

\- Ollama (Qwen 2.5 3B)

\- FastAPI

\- Pytest

\- uv



\## Setup



Clone the repository and navigate into the project directory.



Install dependencies:



```bash

uv sync

```



Create a `.env` file using `.env.example` and configure your Ollama settings.



Make sure Ollama is running and the configured model is available.



\## Run the API



```bash

uv run uvicorn src.api.main:app --reload

```



API documentation:



\- http://127.0.0.1:8000/docs



\## Run Tests



```bash

uv run pytest -v

```



\## Project Structure



```text

agentic-rag-hr-assistant/

├── data/

│   └── documents/

├── scripts/

├── src/

│   ├── agent/

│   ├── api/

│   ├── ingestion/

│   └── retrieval/

├── tests/

├── .env.example

├── .gitignore

├── pyproject.toml

└── README.md

```



\## Current Status



Day 2 of the AI Agent Mastery roadmap.



\- Agentic RAG workflow implemented.

\- FastAPI integration completed.

\- 15 automated tests passing.



