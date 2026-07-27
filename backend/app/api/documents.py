from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models.document import Document, DocumentChunk
from app.services.chunking import chunk_text
from app.services.embedding import generate_embedding
from app.services.pdf_processing import extract_pdf_pages


router = APIRouter()


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Upload a PDF and store page-aware vector chunks.

    Pipeline:
    PDF
      ↓
    extract text page by page
      ↓
    chunk each page
      ↓
    generate embeddings
      ↓
    store chunks with page numbers
    """

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    if file.content_type not in {
        "application/pdf",
        "application/octet-stream",
    }:
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    try:
        file_bytes = await file.read()

        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF is empty.",
            )

        # Returns a list such as:
        # [
        #     {"page_number": 1, "text": "..."},
        #     {"page_number": 2, "text": "..."},
        # ]
        pages = extract_pdf_pages(file_bytes)

        document = Document(
            filename=file.filename,
            content_type=file.content_type,
        )

        db.add(document)

        # Generate document.id without permanently committing yet.
        db.flush()

        global_chunk_index = 0
        chunks_created = 0
        first_chunk = None
        preview_parts = []

        for page in pages:
            page_number = page["page_number"]
            page_text = page["text"]

            preview_parts.append(page_text)

            # Chunk one page at a time so each chunk keeps
            # the correct source page number.
            page_chunks = chunk_text(page_text)

            for chunk in page_chunks:
                cleaned_chunk = chunk.replace("\x00", "").strip()

                if not cleaned_chunk:
                    continue

                embedding = generate_embedding(cleaned_chunk)

                db_chunk = DocumentChunk(
                    document_id=document.id,
                    chunk_index=global_chunk_index,
                    page_number=page_number,
                    text=cleaned_chunk,
                    embedding=embedding,
                )

                db.add(db_chunk)

                if first_chunk is None:
                    first_chunk = cleaned_chunk

                global_chunk_index += 1
                chunks_created += 1

        if chunks_created == 0:
            raise ValueError(
                "No usable text chunks could be created from the PDF."
            )

        # Commit the document and all chunks as one transaction.
        db.commit()
        db.refresh(document)

        preview_text = "\n".join(preview_parts)

        return {
            "document_id": document.id,
            "filename": document.filename,
            "pages_processed": len(pages),
            "chunks_created": chunks_created,
            "status": "processed",
            "size": len(file_bytes),
            "preview": preview_text[:500],
            "first_chunk": first_chunk,
        }

    except HTTPException:
        db.rollback()
        raise

    except ValueError as error:
        db.rollback()

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Document upload failed: {str(error)}",
        ) from error

    finally:
        await file.close()