"""Explicit opt-in for paid checks, always against a separate fixture directory."""
import os
from pathlib import Path
import unittest


def fixture_root(path, production):
    root = Path(path).expanduser().resolve()
    for protected in (production.resolve(), (Path(__file__).resolve().parents[1] / "data").resolve()):
        if root == protected or root in protected.parents or protected in root.parents:
            raise ValueError("Live test data must be separate from business data")
    if not root.is_dir():
        raise ValueError("RAG_TEST_DATA_DIR must be an existing fixture directory")
    return root


LIVE = os.getenv("RAG_RUN_LIVE_TESTS") == "1" and bool(os.getenv("RAG_TEST_DATA_DIR"))
if LIVE:
    from app.api import documents
    from app.core.config import DATA_DIR
    from app.services import catalog, vector_store
    root = fixture_root(os.environ["RAG_TEST_DATA_DIR"], DATA_DIR)
    catalog.DB_PATH = root / "managed" / "catalog.sqlite3"
    vector_store.CHROMA_DIR = root / "chroma"
    documents.UPLOAD_DIR = root / "uploads"

NOTICE = "Paid integration check requires RAG_RUN_LIVE_TESTS=1 and an isolated RAG_TEST_DATA_DIR"
requires_live = unittest.skipUnless(LIVE, NOTICE)


def require_live():
    if not LIVE:
        raise SystemExit(NOTICE)
