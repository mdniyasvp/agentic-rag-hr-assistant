
from src.retrieval.retriever import retrieve_documents
from src.agent.nodes import evaluate_documents, generate


QUESTION = (
    "When is a medical certificate required for sick leave?"
)


def main():

    results = retrieve_documents(
        QUESTION,
        k=3,
    )

    documents = [
        document
        for document, score in results
    ]

    print("========== RETRIEVAL DIAGNOSTIC ==========")
    print("Question:", QUESTION)

    for index, (document, score) in enumerate(
        results,
        start=1,
    ):

        print("\n" + "=" * 60)
        print("Document:", index)
        print("Retrieval score:", score)
        print("Metadata:", document.metadata)
        print("\nContent:")
        print(document.page_content)

    state = {
        "original_question": QUESTION,
        "question": QUESTION,
        "documents": documents,
        "retry_count": 0,
    }

    print("\n========== RELEVANCE DECISION ==========")

    relevance = evaluate_documents(state)

    print(relevance)

    if documents:

        print("\n========== DIRECT GENERATION ==========")

        answer = generate(state)

        print("Generated answer:")
        print(answer["generation"])

        print("Sources:", answer["sources"])


if __name__ == "__main__":
    main()

