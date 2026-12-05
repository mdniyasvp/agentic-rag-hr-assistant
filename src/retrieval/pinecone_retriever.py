
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore

from src.config import (
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    validate_pinecone_config,
)
from src.retrieval.vector_store import get_embedding_model


def load_pinecone_store():
    """Connect to the existing Pinecone index."""

    validate_pinecone_config()

    pc = Pinecone()
    index = pc.Index(PINECONE_INDEX_NAME)

    embeddings = get_embedding_model()

    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        namespace=PINECONE_NAMESPACE,
    )

    return vector_store


def retrieve_from_pinecone(query: str, k: int = 3):
    """Retrieve relevant HR policy documents from Pinecone."""

    vector_store = load_pinecone_store()

    return vector_store.similarity_search_with_score(
        query,
        k=k,
    )


if __name__ == "__main__":

    query = "How many annual paid leave days do employees receive?"

    results = retrieve_from_pinecone(query, k=3)

    print("Query:", query)

    for rank, (document, score) in enumerate(results, start=1):
        print(f"\n--- Result {rank} ---")
        print("Source:", document.metadata.get("source"))
        print("Similarity score:", score)
        print("Content:")
        print(document.page_content)
