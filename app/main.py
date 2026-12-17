from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import config
from app.ingestion import get_vectorstore
from app.rag import ask

app = FastAPI(title="docs-qa-rag", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    collection: str = config.DEFAULT_COLLECTION
    use_rerank: bool = True


class Source(BaseModel):
    page: int | str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


class HealthResponse(BaseModel):
    status: str
    collection: str
    chunks: int


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    # 1. conte os chunks da coleção padrão: get_vectorstore(...)._collection.count()
    # 2. status "ok" se count > 0, senão "empty"
    count = get_vectorstore(config.DEFAULT_COLLECTION)._collection.count()
    status = "ok" if count > 0 else "empty"
    return HealthResponse(
        status=status, collection=config.DEFAULT_COLLECTION, chunks=count
    )


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(body: AskRequest) -> AskResponse:
    # 1. coleção fora de config.COLLECTIONS -> HTTPException(404, ...)
    # 2. coleção vazia (count == 0) -> HTTPException(503, ...)
    # 3. chame ask(body.question, body.collection, body.use_rerank)
    # 4. RuntimeError (chaves ausentes) -> HTTPException(503, mensagem genérica)
    # 5. devolva AskResponse(**result)
    if body.collection not in config.COLLECTIONS:
        raise HTTPException(status_code=404, detail="Collection not found")
    count = get_vectorstore(body.collection)._collection.count()
    if count == 0:
        raise HTTPException(status_code=503, detail="Collection is empty")
    try:
        result = ask(body.question, body.collection, body.use_rerank)
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Service unavailable") from None
    return AskResponse(**result)
