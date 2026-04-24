import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DATA_PATH = Path(os.getenv("DOCBOT_DATA_PATH", "./data/raw"))
DB_PATH = os.getenv("DOCBOT_CHROMA_PATH", "./data/chroma_db")
EMBEDDING_MODEL_NAME = os.getenv("DOCBOT_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 80


def load_pdfs(directory: Path) -> list:
    """Loads all PDF files from a directory, extracts text, and applies source metadata."""
    documents = []

    if not directory.exists():
        print(f"No PDF directory found at {directory}. Create it and add PDFs first.")
        return []

    pdf_files = sorted(directory.glob("*.pdf"))
    
    if not pdf_files:
        print(f"No PDFs found in {directory}. Please add documents and rerun ingestion.")
        return []

    print(f"Loading {len(pdf_files)} PDFs...")
    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = pdf_file.name
            documents.extend(docs)
            print(f"   - Loaded: {pdf_file.name} ({len(docs)} pages)")
        except Exception as e:
            print(f"   - Error loading {pdf_file.name}: {e}")
            
    return documents


def main():
    docs = load_pdfs(DATA_PATH)
    if not docs:
        return

    print("Splitting documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(docs)
    print(f"   -> Created {len(chunks)} text chunks.")

    print(f"Generating embeddings ({EMBEDDING_MODEL_NAME}) and saving to vector store...")
    
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=DB_PATH
    )
    print(f"Success. Data ingested and saved to {DB_PATH}.")


if __name__ == "__main__":
    main()
