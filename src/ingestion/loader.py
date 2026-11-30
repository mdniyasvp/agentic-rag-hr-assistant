from pathlib import Path
from langchain_core.documents import Document

def load_documents(directory: str) -> list[Document]:
	"""Load all TXT documents from a directory."""
	documents = []
	data_path = Path(directory)

	for file_path in data_path.glob("*.txt"):
		text = file_path .read_text(encoding="utf-8")
		
		document = Document(
			page_content= text,
			metadata = {
				"source": file_path.name,
				"file_path" : str(file_path),},)
		documents.append(document)
	return documents

if __name__ == "__main__":
	docs = load_documents("data/documents")
	print(f"Total documents loaded: {len(docs)}")
	
	for doc in docs:
		print("\n Source:", doc.metadata["source"])
		print("Content length:", len(doc.page_content))
		print("preview:", doc.page_content[:200])