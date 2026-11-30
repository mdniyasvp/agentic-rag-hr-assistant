from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ),
    temperature=0,
)


def generate_answer(query: str, context: str) -> str:
    prompt = f"""
You are an HR policy assistant.

Answer the user's question using ONLY the
information provided in the context.

If the answer is not available in the context,
say: "I could not find this information in the HR policy."

Do not invent policies or information.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    return response.content


if __name__ == "__main__":
    from src.retrieval.retriever import retrieve_documents

    query = "How many annual paid leave days do employees receive?"

    results = retrieve_documents(query, k=3)

    context = "\n\n".join(
        document.page_content
        for document, score in results
    )

    answer = generate_answer(query, context)

    print("\nQuestion:", query)
    print("\nGenerated Answer:")
    print(answer)