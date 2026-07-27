from app.services.embedding import generate_embedding


embedding = generate_embedding(
    "Employees may work remotely three days per week."
)

print("Embedding generated successfully.")
print("Vector length:", len(embedding))
print("First five values:", embedding[:5])