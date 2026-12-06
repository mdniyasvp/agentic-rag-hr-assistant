"""from langchain_chroma import Chroma
from src.retrieval.vector_store import get_embedding_model

def load_vector_store():
	embeddings = get_embedding_model()
	vector_store = Chroma(
		collection_name ="hr_policy",
		embedding_function=embeddings,
		persist_directory= "./chroma_db",)

	return vector_store

def retrieve_documents(query: str, k: int= 3):
	vector_store = load_vector_store()
	results = vector_store.similarity_search_with_score(
		query,k=k,)
	return results

if __name__ == "__main__":
	query = "How many annual paid leave days do employees recieve?"
	results = retrieve_documents(query)

	print(f"\n Query: {query}")
	for index, (documents,score) in enumerate(results, start=1):
		print(f"\n ---Result {index} ---")
		print("Source:", documents.metadata.get("source"))
		print("Distance:", score)
		print("Content:")
		print(documents.page_content)"""


from src.config import VECTOR_STORE


def load_vector_store():
    """Load the configured vector database."""

    if VECTOR_STORE == "chroma":
        from langchain_chroma import Chroma
        from src.retrieval.vector_store import get_embedding_model
        from src.config import CHROMA_PERSIST_DIRECTORY

        embeddings = get_embedding_model()

        return Chroma(
            collection_name="hr_policy",
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIRECTORY,
        )

    if VECTOR_STORE == "pinecone":
        from src.retrieval.pinecone_retriever import (
            load_pinecone_store,
        )

        return load_pinecone_store()

    raise ValueError(
        f"Unsupported vector store: {VECTOR_STORE}"
    )


def retrieve_documents(query: str, k: int = 3):
    """Retrieve documents from the configured vector database."""

    vector_store = load_vector_store()

    return vector_store.similarity_search_with_score(
        query,
        k=k,
    )


if __name__ == "__main__":
    query = "How many annual paid leave days do employees receive?"

    results = retrieve_documents(query, k=3)

    print("\nBackend:", VECTOR_STORE)
    print("Query:", query)

    for rank, (document, score) in enumerate(results, start=1):
        print(f"\n--- Result {rank} ---")
        print("Source:", document.metadata.get("source"))
        print("Score:", score)
        print(document.page_content)
