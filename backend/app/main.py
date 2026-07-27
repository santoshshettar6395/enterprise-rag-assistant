from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI

from app.api.documents import router as documents_router
from app.api.query import router as query_router
from app.db.database import engine
from app.models.document import Base

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Enterprise RAG Assistant")

app.include_router(
    documents_router,
    prefix="/documents",
    tags=["documents"]
)

app.include_router(
    query_router,
    prefix="/api",
    tags=["Query"]
)

@app.get("/")
def health_check():
    return {"status": "ok"}