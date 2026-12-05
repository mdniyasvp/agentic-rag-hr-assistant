
from pinecone import Pinecone

from src.config import (
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
)
from src.retrieval.pinecone_store import (
    get_existing_vector_ids,
    delete_obsolete_vectors,
)

pc = Pinecone()
index = pc.Index(PINECONE_INDEX_NAME)

test_id = "temporary-cleanup-test-vector"

# Insert a dummy vector into the dedicated namespace.
index.upsert(
    vectors=[
        {
            "id": test_id,
            "values": [0.01] * 384,
            "metadata": {"source": "temporary_test"},
        }
    ],
    namespace=PINECONE_NAMESPACE,
)

print("Temporary vector inserted.")

# Wait for Pinecone indexing to become visible.
import time

for attempt in range(10):
    existing_ids = get_existing_vector_ids(index)

    if test_id in existing_ids:
        break

    time.sleep(2)

if test_id not in existing_ids:
    raise RuntimeError("Temporary vector was not visible in Pinecone.")

print("Temporary vector found.")

# Preserve the original five IDs.
current_ids = {
    vector_id
    for vector_id in existing_ids
    if vector_id != test_id
}

deleted_count = delete_obsolete_vectors(index, current_ids)

print("Obsolete vectors deleted:", deleted_count)

remaining_ids = get_existing_vector_ids(index)

print("Temporary vector still exists:", test_id in remaining_ids)
print("Remaining vector count:", len(remaining_ids))
