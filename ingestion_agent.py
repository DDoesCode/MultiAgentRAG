import pathfinder  # noqa - must be first
import re
from pathlib import Path
from typing import List, Optional
from logger import setup_logger

logger = setup_logger(__name__)

SUPPORTED_EXT = {
    ".pdf", ".docx", ".doc", ".md", ".markdown", ".txt",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".c",
    ".h", ".go", ".rs", ".rb", ".php", ".swift", ".kt",
    ".html", ".xml", ".json", ".yaml", ".yml", ".csv", ".toml",
    ".ini", ".cfg", ".ipynb",
}
EXCLUDED_EXT = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".svg", ".webp",
    ".mp4", ".avi", ".mov", ".mkv", ".mp3", ".wav", ".aac",
}

class IngestionAgent:
    def process(self, file_paths: List[str]) -> List[dict]:
        docs = []
        for p in file_paths:
            doc = self._load(p)
            if doc:
                docs.append(doc)
        logger.info(f"[Agent1] Ingested {len(docs)} documents.")
        return docs

    def _load(self, file_path: str) -> Optional[dict]:
        p = Path(file_path)
        if not p.exists():
            logger.warning(f"Not found: {file_path}")
            return None
        ext = p.suffix.lower()
        if ext in EXCLUDED_EXT:
            return None
        raw = self._extract(p, ext)
        if not raw:
            return None
        doc_type = self._classify(ext)
        return {
            "file_path": str(p.resolve()),
            "file_name": p.name,
            "extension": ext,
            "doc_type": doc_type,
            "raw_text": raw,
            "cleaned_text": self._clean(raw, doc_type),
            "metadata": {
                "size_bytes": p.stat().st_size,
                "lines": raw.count("\n"),
                "word_count": len(raw.split()),
            },
        }

    def _extract(self, p: Path, ext: str) -> str:
        if ext == ".pdf":
            return self._pdf(p)
        if ext in (".docx", ".doc"):
            return self._docx(p)
        if ext == ".ipynb":
            return self._notebook(p)
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            logger.warning(f"Read failed {p.name}: {e}")
            return ""

    def _pdf(self, p: Path) -> str:
        try:
            import pdfplumber
            parts = []
            with pdfplumber.open(str(p)) as pdf:
                for pg in pdf.pages:
                    t = pg.extract_text()
                    if t:
                        parts.append(t)
            return "\n".join(parts)
        except ImportError:
            pass
        try:
            from PyPDF2 import PdfReader
            r = PdfReader(str(p))
            return "\n".join(pg.extract_text() or "" for pg in r.pages)
        except ImportError:
            logger.error("No PDF library. pip install pdfplumber")
            return ""

    def _docx(self, p: Path) -> str:
        try:
            from docx import Document
            return "\n".join(para.text for para in Document(str(p)).paragraphs)
        except ImportError:
            logger.error("pip install python-docx")
            return ""

    def _notebook(self, p: Path) -> str:
        import json
        nb = json.loads(p.read_text())
        cells = []
        for cell in nb.get("cells", []):
            src = "".join(cell.get("source", []))
            tag = "[MARKDOWN]" if cell.get("cell_type") == "markdown" else "[CODE]"
            cells.append(f"{tag}\n{src}")
        return "\n\n".join(cells)

    def _classify(self, ext: str) -> str:
        if ext == ".pdf": return "pdf"
        if ext in (".docx", ".doc"): return "docx"
        if ext in (".md", ".markdown"): return "markdown"
        if ext == ".csv": return "data"
        if ext in (".py",".js",".ts",".jsx",".tsx",".java",".cpp",".c",
                   ".h",".go",".rs",".rb",".php",".swift",".kt",".ipynb"):
            return "code"
        return "text"

    def _clean(self, text: str, doc_type: str) -> str:
        if doc_type == "code":
            return "\n".join(l.rstrip() for l in text.splitlines())
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s.,;:!?'\"()\-\n]", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()