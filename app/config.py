import os
from pathlib import Path

from dotenv import load_dotenv

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# API keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# Models
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
COHERE_MODEL = os.getenv("COHERE_MODEL", "rerank-v3.5")  # multilingual
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "500"))

# Document processing (baseline; compared against other values in evals)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "4000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "20"))

# Retrieval
RETRIEVER_K = int(os.getenv("RETRIEVER_K", "10"))
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "3"))

# Paths
DATA_DIR = BASE_DIR / "data"
PDF_PATH = DATA_DIR / "os-sertoes.pdf"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BASE_DIR / "chroma_db"))

# Collection-specific chunking settings
COLLECTIONS = {
    "default": {"chunk_size": 4000, "chunk_overlap": 20},
    "chunk1000": {"chunk_size": 1000, "chunk_overlap": 150},
    "chunk4000_clean": {"chunk_size": 4000, "chunk_overlap": 20, "clean_headers": True},
}

# Default collection to use if none is specified
DEFAULT_COLLECTION = os.getenv("DEFAULT_COLLECTION", "chunk4000_clean")


def require_keys() -> None:
    """Fail early with a clear message if a required key is missing."""
    missing = [
        name
        for name, value in {
            "OPENAI_API_KEY": OPENAI_API_KEY,
            "COHERE_API_KEY": COHERE_API_KEY,
        }.items()
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
