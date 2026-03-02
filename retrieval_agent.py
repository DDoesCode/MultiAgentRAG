import pathfinder  # noqa - must be first
from typing import List, Optional, Dict, Any
from logger import setup_logger
from embedding_agent import EmbeddingAgent, COLLECTION_NAME
logger = setup_logger(__name__)


class RetrievalAgent:
    def __init__(self, persist_dir: str = "./chroma_db", **kwargs):
        self.persist_dir = persist_dir
        self._embedder   = EmbeddingAgent(persist_dir=persist_dir)
        self._client     = None
        self._col        = None

    def _init(self):
        if self._client: return
        import chromadb
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._col    = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def process(self, query: str, top_k: int = 6,
                where: Optional[Dict[str, Any]] = None) -> List[dict]:
        self._init()
        count = self._col.count()
        if count == 0:
            logger.warning("Vector DB empty. Index documents first.")
            return []

        query_emb = self._embedder.embed([query])[0]
        params = dict(
            query_embeddings=[query_emb],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        if where:
            params["where"] = where

        res   = self._col.query(**params)
        docs  = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        ids   = res["ids"][0]

        retrieved = [
            {
                "chunk_id":    cid,
                "text":        doc,
                "source_file": m.get("source_file", "unknown"),
                "doc_type":    m.get("doc_type", "unknown"),
                "similarity":  round(1 - dist, 4),
                "metadata":    m,
            }
            for cid, doc, m, dist in zip(ids, docs, metas, dists)
        ]
        retrieved.sort(key=lambda x: x["similarity"], reverse=True)
        logger.info(f"[Agent4] Retrieved {len(retrieved)} chunks.")
        return retrieved


