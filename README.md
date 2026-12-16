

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


## AI Evaluation and Regression Testing

The Agentic RAG HR Assistant includes an automated evaluation framework for measuring response quality, identifying regressions, and validating workflow improvements.

### Evaluation Architecture

- Fixed benchmark dataset containing 15 HR policy questions.
- 13 answerable questions and 2 unanswerable questions.
- Qwen2.5 3B for agent reasoning and response generation.
- Llama 3.2 3B as an independent local evaluation judge.
- Pydantic-based structured evaluation output.
- Automated JSON and CSV evaluation reports.
- Versioned benchmark and regression comparison.

### Evaluation Metrics

- **Correctness:** Factual accuracy of generated answers.
- **Relevance:** Alignment with the user's question.
- **Completeness:** Coverage of requested information.
- **Faithfulness:** Consistency with retrieved policy documents.

### Workflow Optimizations

- Hybrid query routing using deterministic HR-domain phrase matching and LLM classification.
- Hybrid document relevance evaluation using lexical matching and structured LLM grading.
- Query rewriting with bounded retrieval retries.
- Grounded response generation and safe abstention.
- Automated regression tests for routing and relevance integration.

### Benchmark Results

| Metric | Baseline | Improved | Final |
|---|---:|---:|---:|
| Normalized quality score | 74.34% | 94.00% | 94.34% |
| Overall judge score | 3.717 | 4.700 | 4.717 |
| Correctness | 3.533 | 4.533 | 4.600 |
| Relevance | 4.067 | 4.867 | 4.867 |
| Completeness | 3.467 | 4.600 | 4.600 |
| Faithfulness | 3.800 | 4.800 | 4.800 |
| Retrieval retries | 15 | 1 | 1 |
| Missing retrieval sources | 1 | 1 | 0 |
| Automated tests | 15 | 24 | 38 |

### Key Outcomes

- Improved normalized evaluation quality by 20 percentage points.
- Achieved a 26.90% relative improvement in judge-assessed quality.
- Reduced retrieval retries by 93.33%.
- Resolved identified relevance and query-routing failures.
- Successfully executed all 15 benchmark questions.
- Passed all 38 automated tests.

### Running the Evaluation

Generate responses using the current agent implementation:

```bash
uv run python -m evaluation.runner --version final
```

Release the generator model before evaluation:

```bash
ollama stop qwen2.5:3b
```

Evaluate the generated responses:

```bash
uv run python -m evaluation.evaluator --version final
```

Compare the saved benchmark versions:

```bash
uv run python -m evaluation.compare_all
```

Run automated tests:

```bash
uv run python -m pytest -q
```

Existing response and evaluation reports are protected against accidental overwriting. Historical baseline and improved reports represent earlier agent implementations.

### Limitations

The evaluation uses a small, domain-specific benchmark. The normalized judge score is not equivalent to statistical accuracy. The local judge occasionally penalizes correct responses and abstentions, so manual verification remains necessary.

Observed latency varies with model initialization and hardware conditions. Further validation on unseen questions, judge calibration, observability, security testing, and performance optimization is required before production deployment.
