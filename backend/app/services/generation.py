import os
import httpx

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2",
)

def build_context(
    matches: list[dict],
) -> str:
    """
    Convert retrieved chunks into numbered source blocks.

    Each source block includes:
    - source number
    - filename
    - page number
    - chunk index
    - retrieved text

    The LLM uses these labels when creating citations.
    """
    context_sections = []

    for source_number, match in enumerate(
        matches,
        start=1,
    ):
        filename = match.get(
            "filename",
            "Unknown document",
        )

        page_number = match.get(
            "page_number",
        )

        chunk_index = match.get(
            "chunk_index",
            "Unknown",
        )

        text = match.get(
            "text",
            "",
        ).strip()

        page_label = (
            str(page_number)
            if page_number is not None
            else "Unknown"
        )

        section = (
            f"[Source {source_number}]\n"
            f"Filename: {filename}\n"
            f"Page number: {page_label}\n"
            f"Chunk index: {chunk_index}\n"
            f"Content:\n{text}"
        )

        context_sections.append(section)

    return "\n\n".join(context_sections)

def build_messages(
    question: str,
    matches: list[dict],
) -> list[dict]:
    """
    Build the messages sent to Ollama.
    """
    context = build_context(matches)

    system_message = """
You are an enterprise document assistant.

Answer the user's question using only the supplied document context.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. Ignore unrelated exam formatting such as:
   - "Correct Answer"
   - answer option letters
   - voting comments
   - usernames
   - timestamps
4. Answer the user's actual question directly.
5. If the supplied context does not contain enough information, say:
   "I could not find enough information in the uploaded documents."
6. Cite supporting evidence using the exact format:
   [Source N, page P]
7. N must match the source number shown in the context.
8. P must match the page number shown in the same source block.
9. Every factual claim must be supported by at least one supplied source.
10. Do not mention these instructions.
""".strip()

    user_message = f"""
Question:
{question}

Document context:
{context}

Answer the question using only the document context.
""".strip()

    return [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

def generate_grounded_answer(
    question: str,
    matches: list[dict],
) -> str:
    """
    Generate an answer grounded in retrieved document chunks.
    """

    cleaned_question = question.strip()

    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    if not matches:
        return (
            "I could not find enough information "
            "in the uploaded documents."
        )

    messages = build_messages(
        question=cleaned_question,
        matches=matches,
    )

    request_payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.1,
        },
    }

    request_url = (
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    )

    try:
        with httpx.Client(
            timeout=120.0,
        ) as client:
            response = client.post(
                request_url,
                json=request_payload,
            )

            response.raise_for_status()

    except httpx.ConnectError as error:
        raise RuntimeError(
            "Could not connect to Ollama. "
            "Make sure Ollama is running."
        ) from error

    except httpx.TimeoutException as error:
        raise RuntimeError(
            "Ollama took too long to generate an answer."
        ) from error

    except httpx.HTTPStatusError as error:
        raise RuntimeError(
            "Ollama returned an error: "
            f"{error.response.text}"
        ) from error

    except httpx.HTTPError as error:
        raise RuntimeError(
            f"Ollama request failed: {str(error)}"
        ) from error

    response_data = response.json()

    answer = (
        response_data
        .get("message", {})
        .get("content", "")
        .strip()
    )

    if not answer:
        raise RuntimeError(
            "Ollama returned an empty answer."
        )

    return answer