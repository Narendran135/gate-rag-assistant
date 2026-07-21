"""Central configuration. Values come from .env, with defaults for a stock local setup."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent

LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:4b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

TOP_K = int(os.getenv("TOP_K", "4"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

DOCUMENTS_DIR = PROJECT_ROOT / os.getenv("DOCUMENTS_DIR", "data/documents")
VECTORSTORE_DIR = PROJECT_ROOT / os.getenv("VECTORSTORE_DIR", "vectorstore")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "gate_documents")
