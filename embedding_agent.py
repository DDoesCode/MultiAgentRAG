import pathfinder  # noqa - must be first
from typing import List
from logger import setup_logger

logger = setup_logger(__name__)

COLLECTION_NAME = "enterprise_rag"
HF_MODEL        = "sentence-transformers/all-MiniLM-L6-v2"

# ── Module-level singleton — loads once, reused across all calls ──────────────
_LOCAL_MODEL = None

def _get_local_model():
    global _LOCAL_MODEL
    if _LOCAL_MODEL is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading sentence-transformer (all-MiniLM-L6-v2) — one-time load...")
        _LOCAL_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("✅ Model cached.")
    return _LOCAL_MODEL


class EmbeddingAgent:
    def __init__(self, persist_dir: str = "./chroma_db", **kwargs):
        self.persist_dir = persist_dir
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
        logger.info(f"ChromaDB ready at {self.persist_dir}")

    def embed(self, texts: List[str]) -> List[List[float]]:
        return _get_local_model().encode(texts, show_progress_bar=False).tolist()

    def process(self, chunks: List[dict], batch_size: int = 32):
        self._init()
        if not chunks:
            logger.info("[Agent3] No chunks to embed, skipping.")
            return

        ids, texts, metas = [], [], []
        for c in chunks:
            ids.append(c["chunk_id"])
            texts.append(c["text"])
            metas.append({
                "source_file":  c["source_file"],
                "source_path":  c.get("source_path", ""),
                "doc_type":     c["doc_type"],
                "chunk_index":  c["chunk_index"],
                "strategy":     c["strategy"],
                "word_count":   c["metadata"]["word_count"],
            })
        for i in range(0, len(ids), batch_size):
            sl = slice(i, i + batch_size)
            logger.info(f"  Embedding batch {i//batch_size+1} ({len(ids[sl])} chunks)...")
            embs = self.embed(texts[sl])
            self._col.upsert(ids=ids[sl], documents=texts[sl],
                             embeddings=embs, metadatas=metas[sl])
        logger.info(f"[Agent3] ✅ ChromaDB total: {self._col.count()} chunks.")

    def stats(self) -> dict:
        self._init()
        return {
            "total_chunks":    self._col.count(),
            "collection":      COLLECTION_NAME,
            "embedding_model": HF_MODEL,
            "persist_dir":     self.persist_dir,
        }