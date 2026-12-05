
from langchain_chroma import Chroma

from src.config import CHROMA_PERSIST_DIRECTORY
from src.retrieval.vector_store import get_embedding_model
from src.retrieval.pinecone_retriever import load_pinecone_store


QUERIES = [
    "How many annual paid leave days do employees receive?",
    "What is the sick leave entitlement?",
    "How many days in advance must employees request annual leave?",
    "Can unused annual leave be carried forward?",
    "What is the maternity leave policy?",
]

K = 3


def print_results(backend_name, results):
    print(f"\n{'=' * 25} {backend_name} {'=' * 25}")

    for rank, (document, score) in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Source: {document.metadata.get('source', 'Unknown')}")
        print(f"Score: {score}")
        print(f"Content: {document.page_content[:300]}")


def main():
    embeddings = get_embedding_model()

    chroma_store = Chroma(
        collection_name="hr_policy",
        embedding_function=embeddings,
        persist_directory=CHROMA_PERSIST_DIRECTORY,
    )

    pinecone_store = load_pinecone_store()

    for query in QUERIES:
        print(f"\n\n{'#' * 80}")
        print(f"QUERY: {query}")

        chroma_results = chroma_store.similarity_search_with_score(
            query, k=K
        )

        pinecone_results = pinecone_store.similarity_search_with_score(
            query, k=K
        )

        print_results("CHROMA", chroma_results)
        print_results("PINECONE", pinecone_results)


if __name__ == "__main__":
    main()
