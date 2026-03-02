# 🤗 Multi-Agent RAG Pipeline — 100% Free HuggingFace Stack

**Intelligent Enterprise Document Intelligence powered entirely by FREE resources.**

---

## 🆓 Free Stack

| Component | Free Resource | Notes |
|-----------|--------------|-------|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | HF Inference API (free) or local |
| **Vector DB** | **ChromaDB** | Local, open-source, no server needed |
| **LLM** | `microsoft/Phi-3-mini-4k-instruct` | HF Inference API free tier |
| **Orchestration** | **LangGraph** | Open-source, Apache 2.0 |
| **Parsing** | pdfplumber, python-docx | Open-source |

> **Free HF Inference API limits:** ~1000 requests/day · No credit card · Model warm-up ~20s

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     LangGraph Orchestrator                       │
│                                                                  │
│  📥 Agent 1     ✂️ Agent 2      🔢 Agent 3                       │
│  Ingestion  ──▶  Chunking  ──▶  Embedding                       │
│  (PDF/DOCX/      (Semantic/      (HF API →                       │
│   MD/Code)        Code/MD)        ChromaDB)                      │
│                                      │                           │
│                               ┌──────▼──────────┐               │
│                               │   ChromaDB       │               │
│                               │  (Free, Local)   │               │
│                               └──────┬──────────┘               │
│                                      │                           │
│  💡 Agent 5     🔎 Agent 4           │                           │
│  Synthesis  ◀── Retrieval  ◀─────────┘                           │
│  (HF LLM)       (Cosine sim)                                     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Setup

### 1. Get a free HuggingFace token
```
https://huggingface.co/settings/tokens
→ New token → Role: Read → Copy
```

### 2. Install dependencies
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure
```bash
copy .env.example .env
# Edit .env and paste your HF_TOKEN
```

### 4. Run
```bash
# Streamlit UI
streamlit run app.py

# Or CLI
python main.py index  my_contract.pdf policy.docx
python main.py query  "What are the payment terms?"
```

---

## Chunking Strategies

| Strategy | Trigger | Method |
|----------|---------|--------|
| **Semantic** | PDF, DOCX, TXT | Paragraph → sentence boundaries + overlap |
| **Markdown-aware** | `.md` files | Split on `##` / `###` headings |
| **Code-aware** | `.py`, `.js`, etc. | Split on `class` / `def` / `function` |
| **Fixed-size** | CSV, data files | Sliding window with overlap |

---

## Free LLM Options

Set `HF_LLM_MODEL` in `.env` to switch:

```
mistralai/Mistral-7B-Instruct-v0.3   ← default, best quality
HuggingFaceH4/zephyr-7b-beta         ← fast, reliable
google/gemma-2-2b-it                 ← lightweight
microsoft/Phi-3-mini-4k-instruct     ← smallest, fastest
```

---

## Project Structure

```
rag_hf/
├── main.py                   # LangGraph orchestrator
├── app.py                    # Streamlit Web UI
├── requirements.txt          # All-free dependencies
├── .env.example              # Environment template
├── agents/
│   ├── ingestion_agent.py    # Agent 1: Load + preprocess
│   ├── chunking_agent.py     # Agent 2: Adaptive chunking
│   ├── embedding_agent.py    # Agent 3: HF embeddings → ChromaDB
│   ├── retrieval_agent.py    # Agent 4: Cosine similarity search
│   └── synthesis_agent.py    # Agent 5: HF LLM answer generation
└── utils/
    └── logger.py
```

---

## Supported File Types

PDF · DOCX · MD · TXT · Python · JS/TS · Java · C/C++ · Go · Rust · CSV · JSON · YAML · Jupyter  
*(Images, video, audio excluded)*
