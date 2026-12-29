"""Resolve paths relative to this checkout, never the caller's working directory."""
import os
from hashlib import sha256
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=False)


def project_path(variable: str, default: str) -> Path:
    path = Path(os.getenv(variable) or default).expanduser()
    return (ROOT / path).resolve()


INSTANCE = sha256(os.path.normcase(str(ROOT)).encode()).hexdigest()[:16]
DATA_DIR = project_path("RAG_DATA_DIR", "data")
MODEL_DIR = project_path("RAG_RERANK_MODEL_DIR", "models/mmarco-minilm-int8")


def api_key():
    return os.getenv("ZHIPU_API_KEY", "").strip()
