from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.services.retrieval import retrieve_similar_chunks
from app.services.rag import answer_question

router = APIRouter()


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="Question to ask about the uploaded documents."
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of chunks to retrieve."
    )

    document_id: Optional[int] = Field(
        default=None,
        description="Optional document ID to search within."
    )

    minimum_similarity: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score."
    )


class SourceResponse(BaseModel):
    source_number: int
    chunk_id: int
    document_id: int
    filename: str
    page_number: Optional[int] = None
    chunk_index: int
    similarity_score: float
    excerpt: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    matches_found: int
    sources: list[SourceResponse]


@router.post("/query")
def query_documents(
    request: QueryRequest,
    db: Session = Depends(get_db)
):
    """
    Retrieve the most relevant chunks from the vector database.
    """

    try:
        matches = retrieve_similar_chunks(
            db=db,
            question=request.question,
            limit=request.limit,
            document_id=request.document_id,
            minimum_similarity=request.minimum_similarity,
        )

        return {
            "question": request.question,
            "document_id": request.document_id,
            "minimum_similarity": request.minimum_similarity,
            "matches_found": len(matches),
            "matches": matches,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval failed: {str(error)}"
        )


@router.post(
    "/answer",
    response_model=AnswerResponse
)
def answer_documents(
    request: QueryRequest,
    db: Session = Depends(get_db)
):
    """
    Complete RAG pipeline:
    Question
        ↓
    Retrieve Chunks
        ↓
    Send Context to LLM
        ↓
    Return Grounded Answer
    """

    try:
        result = answer_question(
            db=db,
            question=request.question,
            limit=request.limit,
            document_id=request.document_id,
            minimum_similarity=request.minimum_similarity,
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {str(error)}"
        )