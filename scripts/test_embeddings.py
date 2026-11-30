from langchain_huggingface import HuggingFaceEmbeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

sentences = [
    "Employees receive 24 days of annual paid leave.",
    "Employees receive 12 days of sick leave.",
    "What is the yearly vacation allowance?",
]

vectors = embedding_model.embed_documents(sentences)

print("Number of sentences:", len(sentences))
print("Number of vectors:", len(vectors))
print("Vector dimensions:", len(vectors[0]))

print("\nFirst vector preview:")
print(vectors[0][:10])