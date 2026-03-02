"""
pathfinder.py — Import this FIRST in every file.
Sets project path and config for the whole app.
"""
import sys, os
from pathlib import Path

# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = str(Path(__file__).resolve().parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# ── Ollama (LLM) ──────────────────────────────────────────────────────────────
# Recommended models by speed (pull with: ollama pull <model>):
#   phi3          ← fastest,  ~2GB,  good quality
#   llama3.2      ← fast,     ~2GB,  great quality  ← recommended
#   mistral       ← slower,   ~4GB,  high quality
#   llama3        ← slowest,  ~4GB,  best quality
OLLAMA_MODEL = "llama3.2"
os.environ["OLLAMA_MODEL"] = OLLAMA_MODEL