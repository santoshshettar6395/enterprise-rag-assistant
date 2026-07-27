from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def generate_embedding(text: str) -> list[float]:
    """
    Convert text into a 384-dimensional embedding vector
    using a locally running Sentence Transformer model.
    """

    cleaned_text = text.strip()

    if not cleaned_text:
        raise ValueError("Cannot generate an embedding for empty text.")

    embedding = model.encode(
        cleaned_text,
        normalize_embeddings=True
    )

    return embedding.tolist()