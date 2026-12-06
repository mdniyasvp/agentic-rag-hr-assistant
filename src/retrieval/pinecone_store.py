
import time
import hashlib

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone

from src.config import (
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    validate_pinecone_config,
)
from src.ingestion.loader import load_documents
from src.ingestion.chunker import split_documents
from src.retrieval.vector_store import get_embedding_model


def generate_chunk_id(source: str, content: str) -> str:
    """Generate a deterministic ID for a document chunk."""
    unique_content = f"{source}:{content}"

    return hashlib.sha256(
        unique_content.encode("utf-8")
    ).hexdigest()


def get_existing_vector_ids(index):
    """Retrieve all vector IDs from the configured namespace."""
    existing_ids = []

    for page in index.list(namespace=PINECONE_NAMESPACE):
        existing_ids.extend(page)

    return existing_ids



def delete_obsolete_vectors(
    index,
    current_ids: set[str],
    timeout_seconds: int = 60,
    poll_interval: int = 2,
) -> int:
    """Delete obsolete vectors and verify deletion visibility."""

    existing_ids = get_existing_vector_ids(index)

    obsolete_ids = [
        vector_id
        for vector_id in existing_ids
        if vector_id not in current_ids
    ]

    if not obsolete_ids:
        return 0

    # Submit deletions in batches of 100.
    batch_size = 100

    for start in range(0, len(obsolete_ids), batch_size):
        batch = obsolete_ids[start:start + batch_size]

        index.delete(
            ids=batch,
            namespace=PINECONE_NAMESPACE,
        )

    # Poll until all obsolete IDs disappear.
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        remaining_ids = set(get_existing_vector_ids(index))
        still_present = set(obsolete_ids) & remaining_ids

        if not still_present:
            return len(obsolete_ids)

        print(
            f"Waiting for deletion visibility: "
            f"{len(still_present)} vectors remaining..."
        )

        time.sleep(poll_interval)

    raise TimeoutError(
        f"Pinecone deletion was not confirmed within "
        f"{timeout_seconds} seconds. "
        f"Remaining obsolete vectors: {len(still_present)}"
    )



def create_pinecone_store():
    """Load, synchronize, and upsert HR policy chunks."""
    validate_pinecone_config()

    # 1. Load and split documents.
    documents = load_documents("data/documents")
    chunks = split_documents(documents)

    # 2. Generate deterministic IDs.
    ids = [
        generate_chunk_id(
            chunk.metadata["source"],
            chunk.page_content,
        )
        for chunk in chunks
    ]

    current_ids = set(ids)

    # 3. Connect to Pinecone.
    pc = Pinecone()
    index = pc.Index(PINECONE_INDEX_NAME)

    # 4. Remove obsolete vectors from this namespace.
    deleted_count = delete_obsolete_vectors(
        index,
        current_ids,
    )

    # 5. Initialize embedding model and vector store.
    embeddings = get_embedding_model()

    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings,
        namespace=PINECONE_NAMESPACE,
    )

    # 6. Upsert current chunks.
    vector_store.add_documents(
        documents=chunks,
        ids=ids,
    )

    # 7. Inspect index statistics.
    stats = index.describe_index_stats()

    namespace_stats = stats.namespaces.get(
        PINECONE_NAMESPACE
    )

    vector_count = (
        namespace_stats.vector_count
        if namespace_stats
        else 0
    )

    print("\n--- PINECONE INGESTION ---")
    print("Documents loaded:", len(documents))
    print("Chunks processed:", len(chunks))
    print("Obsolete vectors deleted:", deleted_count)
    print("Vectors in namespace:", vector_count)
    print("Index:", PINECONE_INDEX_NAME)
    print("Namespace:", PINECONE_NAMESPACE)

    return vector_store


if __name__ == "__main__":
    create_pinecone_store()
    print("\nPinecone ingestion completed.")
