import pathfinder  # noqa - must be first
import re, uuid
from typing import List
from logger import setup_logger

logger = setup_logger(__name__)

class ChunkingAgent:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64, min_len: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_len = min_len

    def process(self, documents: List[dict]) -> List[dict]:
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self._chunk(doc))
        logger.info(f"[Agent2] Created {len(all_chunks)} chunks from {len(documents)} docs.")
        return all_chunks

    def _chunk(self, doc: dict) -> List[dict]:
        text = doc["cleaned_text"]
        dt = doc["doc_type"]
        if dt == "markdown":
            raw, strategy = self._markdown(text), "markdown_aware"
        elif dt == "code":
            raw, strategy = self._code(text), "code_aware"
        elif dt == "data":
            raw, strategy = self._fixed(text), "fixed_size"
        else:
            raw, strategy = self._semantic(text), "semantic"

        chunks = []
        for i, t in enumerate(raw):
            t = t.strip()
            if len(t) < self.min_len:
                continue
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "text": t,
                "source_file": doc["file_name"],
                "source_path": doc["file_path"],
                "doc_type": dt,
                "chunk_index": i,
                "strategy": strategy,
                "metadata": {
                    "char_count": len(t),
                    "word_count": len(t.split()),
                    "extension": doc["extension"],
                },
            })
        return chunks

    def _semantic(self, text: str) -> List[str]:
        paras = re.split(r"\n\n+", text)
        chunks, cur = [], ""
        for p in paras:
            if len(cur) + len(p) <= self.chunk_size:
                cur += (" " if cur else "") + p
            else:
                if cur: chunks.append(cur)
                if len(p) > self.chunk_size:
                    chunks.extend(self._sentence_split(p)); cur = ""
                else:
                    cur = p
        if cur: chunks.append(cur)
        return self._overlap(chunks)

    def _sentence_split(self, text: str) -> List[str]:
        sents = re.split(r"(?<=[.!?])\s+", text)
        chunks, cur = [], ""
        for s in sents:
            if len(cur) + len(s) <= self.chunk_size:
                cur += (" " if cur else "") + s
            else:
                if cur: chunks.append(cur)
                cur = s
        if cur: chunks.append(cur)
        return chunks

    def _fixed(self, text: str) -> List[str]:
        chunks, start = [], 0
        while start < len(text):
            chunks.append(text[start: start + self.chunk_size])
            start += self.chunk_size - self.chunk_overlap
        return chunks

    def _markdown(self, text: str) -> List[str]:
        parts = re.split(r"(?m)^(#{1,4} .+)$", text)
        chunks, hdr, body = [], "", ""
        for p in parts:
            if re.match(r"^#{1,4} ", p):
                if body.strip(): chunks.append(f"{hdr}\n{body}".strip())
                hdr, body = p, ""
            else:
                body += p
        if body.strip(): chunks.append(f"{hdr}\n{body}".strip())
        final = []
        for c in chunks:
            final.extend(self._semantic(c) if len(c) > self.chunk_size * 2 else [c])
        return final

    def _code(self, text: str) -> List[str]:
        pattern = r"(?m)^(?=class |def |function |const |async function )"
        parts = re.split(pattern, text)
        chunks, cur = [], ""
        for p in parts:
            if len(cur) + len(p) <= self.chunk_size * 2:
                cur += p
            else:
                if cur: chunks.append(cur)
                cur = p
        if cur: chunks.append(cur)
        return chunks or self._fixed(text)

    def _overlap(self, chunks: List[str]) -> List[str]:
        if len(chunks) <= 1: return chunks
        out = [chunks[0]]
        for i in range(1, len(chunks)):
            out.append(chunks[i-1][-self.chunk_overlap:] + " " + chunks[i])
        return out