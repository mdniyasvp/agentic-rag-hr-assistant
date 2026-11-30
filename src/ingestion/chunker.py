from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def split_documents(
	documents: list[Document],
	chunk_size: int=500,
	chunk_overlap: int= 100,
)-> list[Document]:
	
	splitter = RecursiveCharacterTextSplitter(
		chunk_size = chunk_size,
		chunk_overlap =chunk_overlap,
		separators = ["\n\n","\n", ". ", ", ", " ", ""],)
	
	chunks = splitter.split_documents(documents)
	return chunks

if __name__ =="__main__":
	from src.ingestion.loader import load_documents
	documents = load_documents("data/documents")
	chunks = split_documents(documents)

	print(f"Total documents: {len(documents)}")
	print(f"Total chunks: {len(chunks)}")

	for index, chunks in enumerate(chunks):
		print(f"\n ---Chunk {index+1}---")
		print(f"Length:{len(chunks.page_content)}")
		print(chunks.page_content)