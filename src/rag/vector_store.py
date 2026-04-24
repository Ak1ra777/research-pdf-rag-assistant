import os
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStore

DB_PATH = os.getenv("DOCBOT_CHROMA_PATH", "./data/chroma_db")
EMBEDDING_MODEL_NAME = os.getenv("DOCBOT_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Cache the vector store object so it's only loaded once when the app starts
vector_store_instance: Optional[VectorStore] = None

def get_vector_store() -> VectorStore:
    """
    Loads the persisted ChromaDB vector store from disk.
    
    Returns:
        VectorStore: The initialized vector store instance.
    """
    global vector_store_instance

    if vector_store_instance is None:
        if not os.path.exists(DB_PATH):
            raise FileNotFoundError(
                f"Vector database not found at {DB_PATH}. Run 'python scripts/ingest_data.py' first!"
            )
        
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME, 
            model_kwargs={"device": "cpu"},
        )
        
        print(f"Loading Vector Store from {DB_PATH}...")
        vector_store_instance = Chroma(
            persist_directory=DB_PATH,
            embedding_function=embeddings,
        )
        print("Vector Store loaded successfully.")
        
    return vector_store_instance

# The retriever object is used to perform the similarity search
def get_retriever():
    """Returns the VectorStore configured as a Retriever."""
    return get_vector_store().as_retriever(search_kwargs={"k": 4})
