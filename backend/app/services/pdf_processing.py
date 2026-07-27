from io import BytesIO

from pypdf import PdfReader


def extract_pdf_pages(
    file_content: bytes
) -> list[dict]:
    """
    Extract text from a PDF while preserving page numbers.

    Page numbers are returned as human-readable values beginning at 1.
    """

    if not file_content:
        raise ValueError("The uploaded PDF is empty.")

    pdf_stream = BytesIO(file_content)
    reader = PdfReader(pdf_stream)

    extracted_pages = []

    for page_index, page in enumerate(
        reader.pages,
        start=1
    ):
        page_text = page.extract_text() or ""
        cleaned_text = cleaned_text = page_text.replace("\x00", "").strip()

        if not cleaned_text:
            continue

        extracted_pages.append(
            {
                "page_number": page_index,
                "text": cleaned_text
            }
        )

    if not extracted_pages:
        raise ValueError(
            "No readable text was found in the PDF."
        )

    return extracted_pages