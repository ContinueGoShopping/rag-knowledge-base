"""Build outside SQLite, publish conditionally, then compensate obsolete versions."""
import hashlib
import logging
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

from app.core.exceptions import ConfigurationError, DocumentError, ModelTimeout, ServiceError
from app.services import catalog, embedding
from app.services.chunker import ChunkLimitError, validate_options
from app.services.document_metadata import original_name
from app.services.document_processor import EmptyDocumentError, process_document_with_embeddings
from app.services.vector_store import VersionIndex, VectorIndex, collection_name

INDEXES: tuple[VersionIndex, ...] = (VectorIndex(),)
logger = logging.getLogger("rag")


@contextmanager
def exclusive(doc_id):
    # Use IDs returned by SQLite, never arbitrary path components from the request.
    lock = FileLock(str(catalog.DB_PATH.parent / (doc_id + ".lock")))
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise ServiceError("DOCUMENT_BUSY") from exc
    try:
        yield
    finally:
        lock.release()


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def register_legacy(path):
    path = path.resolve()
    info = catalog.file_record(path.name)
    if info is None:
        catalog.register(path.name, original_name(path), digest(path), path.stat().st_size, legacy=True)
        info = catalog.file_record(path.name)
    if info["deleted_at"]:
        raise ServiceError("DOCUMENT_NOT_FOUND")
    latest = catalog.detail(info["document_id"])
    for version in latest["versions"]:
        if (version["version_id"] in (latest["latest_version_id"], latest["active_version_id"])
                and version["sha256"] == info["sha256"]):
            return version
    raise ServiceError("VERSION_CONFLICT")


def failure_code(exc):
    if isinstance(exc, ServiceError):
        return exc.code
    if isinstance(exc, ConfigurationError):
        return "CONFIGURATION_ERROR"
    if isinstance(exc, ModelTimeout):
        return "MODEL_TIMEOUT"
    if isinstance(exc, ChunkLimitError):
        return "CHUNK_LIMIT"
    if isinstance(exc, EmptyDocumentError):
        return "EMPTY_DOCUMENT"
    if isinstance(exc, DocumentError):
        return "INVALID_DOCUMENT"
    return "INTERNAL_ERROR"


def _collect(doc_id):
    """Called under the same OS lock as staging, including during restart recovery."""
    doc = catalog.detail(doc_id, include_deleted=True)
    for v in doc["versions"]:
        if v["status"] == "building":
            # We own the lock, so this attempt lost its worker before publication.
            catalog.fail(v["version_id"], "INTERRUPTED")
        elif v["cleanup"] not in ("pending", "failed"):
            continue
        try:
            for index in INDEXES:
                index.remove(v)
        except Exception as exc:
            catalog.cleanup_result(v["version_id"], failure_code(exc))
        else:
            catalog.cleanup_result(v["version_id"])


def cleanup(doc_id):
    doc = catalog.detail(doc_id, include_deleted=True)
    with exclusive(doc["document_id"]):
        _collect(doc_id)
    return catalog.detail(doc_id, include_deleted=True)


def _best_effort(doc_id):
    try:
        cleanup(doc_id)
    except Exception as exc:
        # Publication/deletion already committed. Pending work remains discoverable.
        logger.warning("cleanup_deferred code=%s", failure_code(exc))


def recover():
    for doc_id in catalog.recovery_ids():
        _best_effort(doc_id)


def delete(doc_id):
    catalog.tombstone(doc_id)
    _best_effort(doc_id)
    return catalog.detail(doc_id, include_deleted=True)


def _response(v, reused):
    return dict(document_id=v["document_id"], version_id=v["version_id"], reused=reused,
                filename=v["saved_filename"], page_count=v["page_count"], char_count=v["char_count"],
                chunk_count=v["chunk_count"], stored_count=0 if reused else v["chunk_count"],
                collection_name=collection_name(v["model"], v["dimensions"]), status="success")


def build(directory, doc_id, expected, options, *, retry=False):
    """Serialize builders per document. DELETE can invalidate a worker without waiting."""
    doc = catalog.detail(doc_id)
    with exclusive(doc["document_id"]):
        if doc["status"] == "building":
            _collect(doc_id)
        config = dict(options, model=embedding.EMBEDDING_MODEL, dimensions=embedding.EMBEDDING_DIMENSIONS)
        v = catalog.claim(doc_id, expected, config, retry=retry)
        if v["status"] == "active":
            return _response(v, True)
        staged = False
        try:
            path = directory / v["saved_filename"]
            if path.is_symlink() or path.resolve().parent != directory.resolve() or not path.is_file():
                raise ServiceError("DOCUMENT_NOT_FOUND")
            if digest(path) != v["sha256"]:
                raise ServiceError("CONTENT_CHANGED")
            validate_options(v["strategy"], v["chunk_size"], v["overlap"])
            result = process_document_with_embeddings(
                path, v["chunk_size"], v["overlap"], v["strategy"], file_info=v)
            # Skip unnecessary writes if a delete happened during the model call.
            catalog.detail(doc_id)
            staged = True
            for index in INDEXES:
                index.stage(v, result)
            catalog.publish(v, result)
        except Exception as exc:
            catalog.fail(v["version_id"], failure_code(exc), staged)
            raise
        finally:
            # Do not interpret a failed publication as permission to delete an active version.
            try:
                _collect(doc_id)
            except Exception as exc:
                logger.warning("cleanup_deferred code=%s", failure_code(exc))
        return _response({**v, **result}, False)
