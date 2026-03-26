"""Configuration constants for the FOSSology Assistant PoC."""

import os

# GitHub
FOSSOLOGY_REPO = "fossology/fossology"
FOSSOLOGY_WIKI_REPO = "fossology/fossology.wiki"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

# Embedding
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Vector store
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
CHROMA_COLLECTION = "fossology_knowledge"

# LLM
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Retrieval
TOP_K_RETRIEVE = 10
TOP_K_RERANK = 5
