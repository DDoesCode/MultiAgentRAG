import pathfinder  # noqa - must be first
"""
Multi-Agent RAG Pipeline — 100% FREE HuggingFace Stack
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Embeddings : HF Inference API — sentence-transformers/all-MiniLM-L6-v2
microsoft/Phi-3-mini-4k-instruct
Vector DB  : ChromaDB (local, open-source, free)
Framework  : LangGraph (open-source, free)
"""


import os, operator, uuid
from typing import TypedDict, List, Optional, Annotated

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from ingestion_agent  import IngestionAgent
from chunking_agent  import ChunkingAgent
from embedding_agent  import EmbeddingAgent
from retrieval_agent  import RetrievalAgent
from synthesis_agent  import SynthesisAgent
from logger import setup_logger

logger = setup_logger(__name__)

class PipelineState(TypedDict):
    query:             str
    document_paths:    List[str]
    raw_documents:     List[dict]
    chunks:            List[dict]
    embeddings_stored: bool
    retrieved_chunks:  List[dict]
    answer:            str
    sources:           List[str]
    messages:          Annotated[List[BaseMessage], operator.add]
    error:             Optional[str]
    current_agent:     str


class MultiAgentRAGOrchestrator:
    def __init__(self, vector_db_path: str = "./chroma_db", llm_model: str = None):
        self.ingestion = IngestionAgent()
        self.chunking  = ChunkingAgent()
        self.embedding = EmbeddingAgent(persist_dir=vector_db_path)
        self.retrieval = RetrievalAgent(persist_dir=vector_db_path)
        self.synthesis = SynthesisAgent(model=llm_model)
        self.graph     = self._build()

    def _ingest(self, state):
        # ── Skip ingestion entirely if no document paths provided ──────────
        if not state.get("document_paths"):
            logger.info("⏭️  [Agent 1] No documents to index — skipping to retrieval.")
            return {**state, "current_agent": "retrieval",
                    "messages": state["messages"] + [AIMessage(content="No new docs — going straight to retrieval.")]}
        logger.info("📥 [Agent 1] Ingestion...")
        try:
            docs = self.ingestion.process(state["document_paths"])
            return {**state, "raw_documents": docs, "current_agent": "chunking",
                    "messages": state["messages"] + [AIMessage(content=f"Ingested {len(docs)} docs.")]}
        except Exception as e:
            return {**state, "error": str(e), "current_agent": "end"}

    def _chunk(self, state):
        if not state.get("raw_documents"):
            logger.info("⏭️  [Agent 2] No raw documents — skipping chunking.")
            return {**state, "current_agent": "retrieval",
                    "messages": state["messages"] + [AIMessage(content="No docs to chunk.")]}
        logger.info("✂️  [Agent 2] Chunking...")
        try:
            chunks = self.chunking.process(state["raw_documents"])
            return {**state, "chunks": chunks, "current_agent": "embedding",
                    "messages": state["messages"] + [AIMessage(content=f"Created {len(chunks)} chunks.")]}
        except Exception as e:
            return {**state, "error": str(e), "current_agent": "end"}

    def _embed(self, state):
        logger.info("🔢 [Agent 3] Embedding → ChromaDB...")
        try:
            self.embedding.process(state["chunks"])
            return {**state, "embeddings_stored": True, "current_agent": "retrieval",
                    "messages": state["messages"] + [AIMessage(content="Embeddings stored.")]}
        except Exception as e:
            return {**state, "error": str(e), "current_agent": "end"}

    def _retrieve(self, state):
        logger.info("🔎 [Agent 4] Retrieval...")
        try:
            chunks = self.retrieval.process(state["query"], top_k=6)
            return {**state, "retrieved_chunks": chunks, "current_agent": "synthesis",
                    "messages": state["messages"] + [AIMessage(content=f"Retrieved {len(chunks)} chunks.")]}
        except Exception as e:
            return {**state, "error": str(e), "current_agent": "end"}

    def _synthesize(self, state):
        logger.info("💡 [Agent 5] Synthesis...")
        try:
            answer, sources = self.synthesis.process(state["query"], state["retrieved_chunks"])
            return {**state, "answer": answer, "sources": sources, "current_agent": "end",
                    "messages": state["messages"] + [AIMessage(content=answer)]}
        except Exception as e:
            return {**state, "error": str(e), "current_agent": "end"}

    def _route(self, state):
        if state.get("error"):
            return END
        return state.get("current_agent", END)

    def _build(self):
        b = StateGraph(PipelineState)
        for name, fn in [("ingestion", self._ingest), ("chunking", self._chunk),
                         ("embedding", self._embed), ("retrieval", self._retrieve),
                         ("synthesis", self._synthesize)]:
            b.add_node(name, fn)
        b.set_entry_point("ingestion")
        route_map = {"chunking": "chunking", "embedding": "embedding",
                     "retrieval": "retrieval", "synthesis": "synthesis",
                     "end": END, END: END}
        for node in ["ingestion", "chunking", "embedding", "retrieval", "synthesis"]:
            b.add_conditional_edges(node, self._route, route_map)
        return b.compile(checkpointer=MemorySaver())

    def index_documents(self, document_paths: List[str]) -> dict:
        state: PipelineState = {
            "query": "", "document_paths": document_paths,
            "raw_documents": [], "chunks": [], "embeddings_stored": False,
            "retrieved_chunks": [], "answer": "", "sources": [],
            "messages": [HumanMessage(content="Index")],
            "error": None, "current_agent": "ingestion",
        }
        r = self.graph.invoke(state, {"configurable": {"thread_id": "indexing"}})
        return {"chunks_created": len(r.get("chunks", [])),
                "embeddings_stored": r.get("embeddings_stored", False),
                "error": r.get("error")}

    def query(self, question: str, document_paths: List[str] = None) -> dict:
        state: PipelineState = {
            "query": question, "document_paths": document_paths or [],
            "raw_documents": [], "chunks": [], "embeddings_stored": False,
            "retrieved_chunks": [], "answer": "", "sources": [],
            "messages": [HumanMessage(content=question)],
            "error": None,
            # Skip ingestion/chunking/embedding if no new docs provided
            "current_agent": "ingestion" if document_paths else "retrieval",
        }
        r = self.graph.invoke(state, {"configurable": {"thread_id": str(uuid.uuid4())}})
        return {"query": question, "answer": r.get("answer", "No answer."),
                "sources": r.get("sources", []),
                "chunks_retrieved": len(r.get("retrieved_chunks", [])),
                "error": r.get("error")}


if __name__ == "__main__":
    import sys, json
    rag = MultiAgentRAGOrchestrator()
    if len(sys.argv) < 2:
        print("python main.py index <file1> ...\npython main.py query '<question>'")
        sys.exit(1)
    if sys.argv[1] == "index":
        print(json.dumps(rag.index_documents(sys.argv[2:]), indent=2))
    elif sys.argv[1] == "query":
        r = rag.query(sys.argv[2], sys.argv[3:] or None)
        print(f"\nQ: {r['query']}\n\nA: {r['answer']}")
        if r["sources"]: print(f"\nSources: {', '.join(r['sources'])}")


