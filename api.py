"""
FastAPI backend — wraps the multi-agent RAG pipeline.
Run: uvicorn api:app --reload --port 8000
"""
import pathfinder  # noqa
import os, shutil, tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from main import MultiAgentRAGOrchestrator
from embedding_agent import EmbeddingAgent

app = FastAPI(title="RAG Intelligence Platform", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

chosen_model = os.environ.get("OLLAMA_MODEL", "llama3.2")
rag = MultiAgentRAGOrchestrator(llm_model=chosen_model)


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    chunks_retrieved: int
    model: str


@app.get("/health")
def health():
    return {"status": "ok", "model": chosen_model}


@app.get("/stats")
def stats():
    try:
        return EmbeddingAgent().stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index")
async def index_documents(files: List[UploadFile] = File(...)):
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            fp = Path(tmp) / f.filename
            fp.write_bytes(await f.read())
            paths.append(str(fp))
        result = rag.index_documents(paths)
    if result.get("error"):
        raise HTTPException(status_code=500, detail=result["error"])
    return result


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    result = rag.query(req.question)
    if result.get("error"):
        raise HTTPException(status_code=500, detail=result["error"])
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        chunks_retrieved=result["chunks_retrieved"],
        model=chosen_model,
    )