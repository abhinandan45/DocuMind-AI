from fastapi import FastAPI
from pydantic import BaseModel
from src.crag import ask

app = FastAPI(title="DocuMind AI")


class Query(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_endpoint(q: Query):
    r = ask(q.question)
    return {
        "answer": r["answer"],
        "rewrites": r["tries"],
        "seconds": round(r["seconds"], 1),
        "sources": [{"file": c["file"], "page": c["page"]} for c in r["chunks"]],
    }