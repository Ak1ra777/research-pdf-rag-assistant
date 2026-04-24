from contextlib import asynccontextmanager

from dotenv import load_dotenv  # type: ignore
from fastapi import FastAPI  # type: ignore
import uvicorn  # type: ignore

load_dotenv()

from .routes import router as chat_router
from src.rag.vector_store import get_vector_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_vector_store()
        print("Application is READY and Vector Store is loaded.")
    except FileNotFoundError as e:
        raise RuntimeError(
            "Vector database not found. Run scripts/ingest_data.py first."
        ) from e

    yield


app = FastAPI(
    title="GenAI Research DocBot API",
    description="RAG endpoint for querying PDFs with source citations.",
    version="v1",
    lifespan=lifespan,
)

app.include_router(chat_router, prefix="/api/v1")


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
