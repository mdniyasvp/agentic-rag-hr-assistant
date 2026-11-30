import hashlib
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.ingestion.loader import load_documents
from src.ingestion.chunker import split_documents


def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

def generate_chunk_id(source: str, content: str) -> str:
    """Generate a deterministic ID for a document chunk."""
    unique_content = f"{source}:{content}"
    return hashlib.sha256(
        unique_content.encode("utf-8")
    ).hexdigest()


def create_vector_store():
    documents = load_documents("data/documents")
    chunks = split_documents(documents)

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name="hr_policy",
        embedding_function=embeddings,
        persist_directory="./chroma_db",
    )

    ids = [
        generate_chunk_id(
            chunk.metadata["source"],
            chunk.page_content,
        )
        for chunk in chunks
    ]

    # Add current chunks using their stable IDs.
    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    # Find records that are no longer part of the current documents.
    existing_ids = vector_store.get()["ids"]
    stale_ids = list(set(existing_ids) - set(ids))

    # Remove obsolete records.
    if stale_ids:
        vector_store.delete(ids=stale_ids)

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks processed: {len(chunks)}")
    print(f"Obsolete chunks removed: {len(stale_ids)}")
    print(f"Vectors stored: {vector_store._collection.count()}")

    return vector_store

if __name__ == "__main__":
    store = create_vector_store()
    print("ChromaDB vector store updated successfully.")