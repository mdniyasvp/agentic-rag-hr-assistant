
import os

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

api_key = os.getenv("PINECONE_API_KEY")
index_name = os.getenv("PINECONE_INDEX_NAME")

if not api_key or not index_name:
    raise ValueError("Pinecone configuration is missing.")

pc = Pinecone(api_key=api_key)

existing_indexes = pc.list_indexes().names()

if index_name not in existing_indexes:
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1",
        ),
    )
    print(f"Index '{index_name}' creation requested.")
else:
    print(f"Index '{index_name}' already exists.")

index_description = pc.describe_index(index_name)

print("\nIndex details:")
print("Name:", index_description.name)
print("Dimension:", index_description.dimension)
print("Metric:", index_description.metric)
print("Status:", index_description.status)
