"""Settings. Everything runs locally."""
import os
from urllib.parse import urlparse
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
if urlparse(OLLAMA_HOST).hostname not in ("127.0.0.1", "localhost"):
    raise ValueError("OLLAMA_HOST must be local: cloud inference is not allowed.")
CHUNK_WORDS, OVERLAP_WORDS, TOP_K = 220, 40, 3
MIN_SIMILARITY = 0.45  # tune for your document
NUM_CTX = 2048
MAX_FILE_MB, MAX_PAGES, MAX_QUESTION_CHARS, COOLDOWN_SECONDS = 25, 500, 500, 3
CHROMA_DIR = "data/chroma"
NOT_FOUND = "I could not find this information in the uploaded document"
