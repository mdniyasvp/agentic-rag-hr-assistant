import os
from pathlib import Path
from dotenv import load_dotenv
#Resolve the project root independently of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

#Embedding configuration
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-miniLM-L6-v2",
)

#chromadb configuration
CHROMA_PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIRECTORY",
    "./chroma_db",
)

#pinecone configuration
PINECONE_API_KEY =os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "hr-policy",)

def validate_pinecone_config() -> None:
    """Ensure required Pinecone settings are available."""

    if not PINECONE_API_KEY:
        raise ValueError("Pinecone key is missing")
    if not PINECONE_INDEX_NAME:
        raise ValueError("Pinecone Index name is missing.")


VECTOR_STORE = os.getenv("VECTOR_STORE", "chroma").strip().lower()

if VECTOR_STORE not in {"chroma", "pinecone"}:
    raise ValueError(
        "VECTOR_STORE must be either 'chroma' or 'pinecone'."
    )