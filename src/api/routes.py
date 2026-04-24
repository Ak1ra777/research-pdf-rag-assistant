from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.rag.chain import answer_question

router = APIRouter()


class QueryRequest(BaseModel):
    """Schema for the incoming user query."""

    question: str = Field(..., description="The user's research question to be answered.")


class SourceCitation(BaseModel):
    """Retrieved source used to produce the answer."""

    source: str = Field(..., description="Source document filename.")
    page: int | None = Field(None, description="One-based page number when available.")
    snippet: str = Field(..., description="Short retrieved text snippet.")


class QueryResponse(BaseModel):
    """Schema for the outgoing response."""

    answer: str = Field(..., description="The context-grounded response from the RAG agent.")
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description="Document chunks retrieved for the answer.",
    )


@router.post("/chat", response_model=QueryResponse)
async def chat_endpoint(request: QueryRequest) -> QueryResponse:
    """
    Receives a question, retrieves context from the vector database, and 
    generates a grounded response using the RAG chain.
    """
    try:
        result = answer_question(request.question)
        return QueryResponse(**result)
        
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error.") from e
