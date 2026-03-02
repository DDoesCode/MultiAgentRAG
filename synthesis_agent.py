import pathfinder  # noqa - must be first
import os, requests, json
from typing import List, Tuple
from logger import setup_logger

logger = setup_logger(__name__)

OLLAMA_URL    = "http://localhost:11434/api/chat"
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

SYSTEM_PROMPT = (
    "You are an Intelligent Enterprise Document Assistant. "
    "Answer ONLY from the provided context. Do not hallucinate. "
    "Cite sources using [Source: filename]. "
    "If the answer is not in the context, say so clearly."
)

PROMPT_TEMPLATE = """## Context:
{context}

## Question:
{query}

Answer concisely and cite every claim with [Source: filename]."""


class OllamaGenerator:
    def __init__(self, model: str = None):
        self.model = model or DEFAULT_MODEL

    def generate(self, prompt: str) -> str:
        payload = {
            "model":    self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            "stream": True,   # stream so we don't hit read timeout waiting for full response
            "options": {
                "temperature": 0.2,
                "top_p":       0.9,
                "num_predict": 512,   # max tokens to generate
            },
        }
        try:
            r = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=(10, 300))
            # (10s connect timeout, 300s per-chunk read timeout)
            r.raise_for_status()

            full_response = []
            for line in r.iter_lines():
                if line:
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    full_response.append(token)
                    if chunk.get("done"):
                        break

            return "".join(full_response).strip()

        except requests.exceptions.ConnectionError:
            return (
                "⚠️ Ollama is not running.\n\n"
                "Start it with:  ollama serve\n"
                f"Model needed:   ollama pull {self.model}"
            )
        except requests.exceptions.Timeout:
            return (
                f"⚠️ Ollama timed out (model: {self.model}).\n\n"
                "Try a lighter model — change OLLAMA_MODEL in pathfinder.py:\n"
                "  llama3.2  ← recommended (fast, 2GB)\n"
                "  phi3      ← fastest"
            )


class SynthesisAgent:
    def __init__(self, model: str = None, max_ctx_chars: int = 6000, **kwargs):
        self.generator     = OllamaGenerator(model=model)
        self.max_ctx_chars = max_ctx_chars

    def process(self, query: str, chunks: List[dict]) -> Tuple[str, List[str]]:
        if not chunks:
            return "No relevant documents found. Please index documents first.", []
        context_str, sources = self._build_context(chunks)
        prompt = PROMPT_TEMPLATE.format(context=context_str, query=query)
        logger.info(f"[Agent5] Calling Ollama ({self.generator.model})...")
        answer = self.generator.generate(prompt)
        return answer, list(set(sources))

    def _build_context(self, chunks: List[dict]) -> Tuple[str, List[str]]:
        parts, sources, total = [], [], 0
        for i, c in enumerate(chunks):
            text = c.get("text", "")
            src  = c.get("source_file", "unknown")
            sim  = c.get("similarity", 0)
            if total + len(text) > self.max_ctx_chars:
                rem = self.max_ctx_chars - total
                if rem > 100:
                    text = text[:rem] + "..."
                else:
                    break
            parts.append(f"[Chunk {i+1}] Source: {src} | Score: {sim:.2%}\n{text}")
            sources.append(src)
            total += len(text)
        return "\n\n---\n\n".join(parts), sources