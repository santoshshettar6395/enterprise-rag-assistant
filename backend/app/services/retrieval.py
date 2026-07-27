from typing import Optional

from sqlalchemy.orm import Session

from app.models.document import Document, DocumentChunk
from app.services.embedding import generate_embedding


def retrieve_similar_chunks(
    db: Session,
    question: str,
    limit: int = 5,
    document_id: Optional[int] = None,
    minimum_similarity: float = 0.35
) -> list[dict]:
    """
    Find document chunks that are semantically similar to a question.

    Args:
        db:
            SQLAlchemy database session.

        question:
            The user's natural-language question.

        limit:
            Maximum number of final matches to return.

        document_id:
            Optional document ID. When provided, search only that document.

        minimum_similarity:
            Ignore chunks whose cosine similarity is below this value.

    Returns:
        A list of matching chunks ordered from most similar to least similar.
    """

    cleaned_question = question.strip()

    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    if limit < 1:
        raise ValueError("Limit must be at least 1.")

    if not 0 <= minimum_similarity <= 1:
        raise ValueError(
            "Minimum similarity must be between 0 and 1."
        )

    question_embedding = generate_embedding(cleaned_question)

    distance = DocumentChunk.embedding.cosine_distance(
        question_embedding
    ).label("distance")

    query = (
        db.query(
            DocumentChunk,
            Document.filename,
            distance
        )
        .join(
            Document,
            Document.id == DocumentChunk.document_id
        )
        .filter(
            DocumentChunk.embedding.isnot(None)
        )
    )

    if document_id is not None:
        query = query.filter(
            DocumentChunk.document_id == document_id
        )

    candidate_limit = limit * 5

    results = (
        query
        .order_by(distance)
        .limit(candidate_limit)
        .all()
    )

    matches = []
    selected_chunk_locations = []

    for chunk, filename, cosine_distance in results:
        similarity_score = 1 - float(cosine_distance)

        if similarity_score < minimum_similarity:
            continue

        is_adjacent_duplicate = any(
            selected_document_id == chunk.document_id
            and abs(selected_chunk_index - chunk.chunk_index) <= 1
            for selected_document_id, selected_chunk_index
            in selected_chunk_locations
        )

        if is_adjacent_duplicate:
            continue

        matches.append(
            {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "filename": filename,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "similarity_score": round(
                    similarity_score,
                    4
                )
            }
        )

        selected_chunk_locations.append(
            (
                chunk.document_id,
                chunk.chunk_index
            )
        )

        if len(matches) == limit:
            break

    return matches