"""Versioned Chroma writes. The original collection is only used for legacy lookup."""
from hashlib import sha256
from contextlib import ExitStack
from threading import Lock
from typing import Protocol

import chromadb
from chromadb.errors import NotFoundError

from app.core.config import DATA_DIR
from app.core.exceptions import database_call
from app.services import catalog
from app.services.document_metadata import source_metadata

CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION_NAME = "rag_knowledge_base"
LEGACY_PROFILE = ("embedding-3", 1024)
WRITE_BATCH = 256
_clients = {}
_client_lock = Lock()


def _client(directory):
    # Chroma retains native resources for each client until explicitly closed.
    with _client_lock:
        if directory not in _clients:
            _clients[directory] = chromadb.PersistentClient(path=str(directory))
        return _clients[directory]


def close_clients():
    with _client_lock, ExitStack() as pending:
        while _clients:
            _, client = _clients.popitem()
            pending.callback(client.close)


def get_collection():
    """Open existing legacy data without creating, upserting or deleting a collection."""
    if not (CHROMA_DIR / "chroma.sqlite3").is_file():
        return None
    client = _client(CHROMA_DIR)
    try:
        return client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    except NotFoundError:
        return None


def collection_name(model, dimensions):
    key = sha256(model.encode()).hexdigest()[:16]
    return f"rag_versions_{key}_{dimensions}"


def managed_collection(model, dimensions):
    client = _client(catalog.DB_PATH.parent / "chroma")
    return client.get_or_create_collection(
        name=collection_name(model, dimensions), embedding_function=None,
        configuration={"hnsw": {"space": "l2"}},
    )


class VersionIndex(Protocol):
    """Stage a complete version before publication. Removal must be idempotent."""
    def stage(self, version: dict, result: dict) -> None: ...
    def remove(self, version: dict) -> None: ...


class VectorIndex:
    def stage(self, version, result):
        chunks = result["chunks"]
        if not chunks or len(chunks) != result["chunk_count"]:
            raise ValueError("Invalid chunk count")
        if any(c["chunk_index"] != i or len(c["embedding"]) != version["dimensions"]
               for i, c in enumerate(chunks)):
            raise ValueError("Invalid chunk index or dimensions")
        with database_call():
            collection = managed_collection(version["model"], version["dimensions"])
            for offset in range(0, len(chunks), WRITE_BATCH):
                batch = chunks[offset:offset + WRITE_BATCH]
                ids = [f"{version['version_id']}_{c['chunk_index']}" for c in batch]
                collection.upsert(
                    ids=ids,
                    documents=[c["text"] for c in batch],
                    embeddings=[c["embedding"] for c in batch],
                    metadatas=[dict(source_metadata(c), document_id=version["document_id"],
                                    version_id=version["version_id"]) for c in batch],
                )
                saved = collection.get(ids=ids, where={"version_id": version["version_id"]}, include=[])
                if set(saved["ids"]) != set(ids):
                    raise RuntimeError("Incomplete vector write")

    def remove(self, version):
        with database_call():
            collection = managed_collection(version["model"], version["dimensions"])
            where = {"version_id": version["version_id"]}
            collection.delete(where=where)
            if collection.get(where=where, limit=1, include=[])["ids"]:
                raise RuntimeError("Incomplete vector cleanup")
