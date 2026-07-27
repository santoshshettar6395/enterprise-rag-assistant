from typing import Optional

from sqlalchemy.orm import Session

from app.services.generation import generate_grounded_answer
from app.services.retrieval import retrieve_similar_chunks


def create_excerpt(
    text: str,
    maximum_length: int = 240,
) -> str:
    """
    Create a short preview of a retrieved source chunk.
    """

    cleaned_text = " ".join(text.split())

    if len(cleaned_text) <= maximum_length:
        return cleaned_text

    shortened_text = cleaned_text[:maximum_length]

    if " " in shortened_text:
        shortened_text = shortened_text.rsplit(" ", 1)[0]

    return shortened_text + "..."


def answer_question(
    db: Session,
    question: str,
    limit: int = 5,
    document_id: Optional[int] = None,
    minimum_similarity: float = 0.35,
) -> dict:
    """
    Run the complete RAG pipeline.

    Flow:
    1. Retrieve relevant chunks.
    2. Generate a grounded answer.
    3. Return structured source citations.
    """

    matches = retrieve_similar_chunks(
        db=db,
        question=question,
        limit=limit,
        document_id=document_id,
        minimum_similarity=minimum_similarity,
    )

    answer = generate_grounded_answer(
        question=question,
        matches=matches,
    )

    sources = []

    for source_number, match in enumerate(
        matches,
        start=1,
    ):
        sources.append(
            {
                "source_number": source_number,
                "chunk_id": match["chunk_id"],
                "document_id": match["document_id"],
                "filename": match["filename"],
                "page_number": match.get("page_number"),
                "chunk_index": match["chunk_index"],
                "similarity_score": match["similarity_score"],
                "excerpt": create_excerpt(match["text"]),
            }
        )

    return {
        "question": question,
        "answer": answer,
        "matches_found": len(matches),
        "sources": sources,
    }