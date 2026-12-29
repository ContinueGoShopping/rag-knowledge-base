import logging
import math
from collections import Counter, defaultdict
from threading import Lock

from app.core.timing import stage
from app.core.exceptions import ServiceError, database_call, model_call
from app.services import catalog, embedding, vector_store
from app.services.bm25 import BM25Index, tokenize
from app.services.embedding import embed_texts
from app.services.vector_store import LEGACY_PROFILE, get_collection, managed_collection
from app.services.document_metadata import ranked, source_metadata
from app.services.rrf import DEFAULT_K, fuse
from app.services.reranker import DEFAULT_POOL, reranker


def _shadowed(metadata, hidden):
    return any((metadata.get(key) or "").casefold() in hidden for key in ("saved_filename", "source"))


def _legacy_ids(legacy, hidden):
    # Chroma string filters are case-sensitive. Resolve actual legacy IDs before ANN.
    excluded = {name.casefold() for name in hidden}
    rows = legacy.get(include=["metadatas"])
    return [cid for cid, meta in zip(rows["ids"], rows["metadatas"], strict=True)
            if not _shadowed(meta, excluded)]


def _targets(snapshot, profile=None):
    """Text reads may span all models. Vector distances require one exact profile."""
    active, hidden = snapshot
    groups = defaultdict(list)
    for model, dimensions, version in active:
        if profile is None or profile == (model, dimensions):
            groups[model, dimensions].append(version)
    legacy = get_collection() if profile in (None, LEGACY_PROFILE) else None
    if legacy is not None:
        ids = _legacy_ids(legacy, hidden) if hidden else None
        if ids is None or ids:
            yield legacy, {"ids": ids} if ids else {}
    for key, versions in groups.items():
        yield managed_collection(*key), {"where": {"version_id": {"$in": versions}}}


def _expected_count(filters):
    if "ids" in filters:
        return len(filters["ids"])
    counts = catalog.active_chunk_counts()
    return sum(counts.get(v, 0) for v in filters["where"]["version_id"]["$in"])


def _filtered_top(collection, filters, vector, top_k, expected):
    """Recover a short filtered ANN result from the same published squared-L2 vectors."""
    best = []
    page_size = 128
    for offset in range(0, expected, page_size):
        page = collection.get(**filters, include=["embeddings", "documents", "metadatas"],
                              offset=offset, limit=page_size)
        if len(page["ids"]) != min(page_size, expected - offset):
            raise ValueError("Published vector set incomplete")
        for cid, text, meta, embedding in zip(page["ids"], page["documents"], page["metadatas"],
                                              page["embeddings"], strict=True):
            distance = sum((float(a) - float(b)) ** 2 for a, b in zip(vector, embedding, strict=True))
            if not math.isfinite(distance):
                raise ValueError("Non-finite vector distance")
            best.append((cid, text, meta, distance))
        best = sorted(best, key=lambda row: (row[3], row[0]))[:top_k]
    return best


def _query(collection, filters, vector, limit, snapshot):
    with stage("chroma"), database_call():
        result = collection.query(query_embeddings=[vector], n_results=limit,
                                  include=["documents", "metadatas", "distances"], **filters)
        rows = list(zip(*(result[k][0] for k in ("ids", "documents", "metadatas", "distances")),
                        strict=True))
    if filters and len(rows) < limit:
        expected = _expected_count(filters)
        if len(rows) < min(limit, expected) and snapshot == catalog.visibility():
            logging.getLogger("rag").warning("short_filtered_query returned=%d expected_top=%d",
                                             len(rows), min(limit, expected))
            try:
                with stage("chroma_recovery"), database_call():
                    return _filtered_top(collection, filters, vector, limit, expected)
            except ServiceError:
                if snapshot == catalog.visibility():
                    raise
                # The caller retries changed snapshots using the same query vector.
                return []
    return rows


def retrieve_chunks(question: str, top_k: int = 3, max_distance: float | None = None) -> list[dict]:
    """Only query the configured model and dimension, with visibility applied before ANN."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("用户问题不能为空，且必须是字符串")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k 必须是正整数")
    if max_distance is not None and (type(max_distance) not in (int, float)
                                     or not math.isfinite(max_distance) or max_distance < 0):
        raise ValueError("max_distance 必须是非负有限数字")

    profile = (embedding.EMBEDDING_MODEL, embedding.EMBEDDING_DIMENSIONS)
    vector = None
    for _ in range(3):
        snapshot = catalog.visibility()
        with stage("chroma"), database_call():
            targets = [(c, filters, c.count()) for c, filters in _targets(snapshot, profile)]
        hits = []
        for collection, filters, count in targets:
            if not count:
                if "where" in filters and snapshot == catalog.visibility():
                    raise ServiceError("DATABASE_ERROR")
                continue
            if vector is None:
                with model_call("EMBEDDING_ERROR"):
                    vector = embed_texts([question.strip()], model=profile[0], dimensions=profile[1])[0]
            rows = _query(collection, filters, vector, min(top_k, count), snapshot)
            with database_call():
                for cid, text, metadata, value in rows:
                    distance = float(value)
                    if not math.isfinite(distance):
                        raise ValueError("数据库返回了非法距离")
                    if max_distance is None or distance <= max_distance:
                        hits.append(dict(id=cid, text=text, distance=distance,
                                         **source_metadata(metadata)))
        # A switch during embedding/query must not let stale candidates consume slots.
        if snapshot == catalog.visibility():
            return sorted(hits, key=lambda chunk: chunk["distance"])[:top_k]
    raise ServiceError("VERSION_CONFLICT")


def _build_bm25(snapshot):
    # Read exactly the published chunks. No re-parsing, embeddings or parallel write log.
    chunks, counts = [], Counter()
    for collection, filters in _targets(snapshot):
        rows = collection.get(include=["documents", "metadatas"], **filters)
        for cid, text, meta in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True):
            if meta.get("version_id"):
                counts[meta["version_id"]] += 1
            chunks.append(dict(id=cid, text=text, **source_metadata(meta)))
    if dict(counts) != catalog.active_chunk_counts():
        raise ValueError("Incomplete version while rebuilding BM25")
    return BM25Index(chunks)


class KeywordCache:
    """Only swap in a complete index for an unchanged published catalog."""

    def __init__(self):
        self._lock = Lock()
        self._key = self._index = None

    def clear(self):
        with self._lock:
            self._key = self._index = None

    def search(self, question, top_k):
        terms = tokenize(question)
        if not terms:
            return []
        for _ in range(3):
            with self._lock:
                snapshot = catalog.visibility()
                key = (catalog.DB_PATH, vector_store.CHROMA_DIR, snapshot)
                if key != self._key:
                    try:
                        with stage("bm25_build"):
                            fresh = _build_bm25(snapshot)
                    except Exception as exc:
                        if snapshot != catalog.visibility():
                            continue
                        raise ServiceError("BM25_UNAVAILABLE") from exc
                    if snapshot != catalog.visibility():
                        continue
                    self._key, self._index = key, fresh
                index = self._index
            with stage("bm25_search"):
                hits = index.search_terms(terms, top_k)
            if snapshot == catalog.visibility():
                return hits
        raise ServiceError("VERSION_CONFLICT")


keywords = KeywordCache()


def _dense(question, top_k, name="dense"):
    return [ranked(c, rank, c["distance"], name)
            for rank, c in enumerate(retrieve_chunks(question, top_k), 1)]


def pool_size(top_k, rerank, rerank_pool):
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not rerank:
        return top_k
    pool = max(DEFAULT_POOL, top_k) if rerank_pool is None else rerank_pool
    if type(pool) is not int or pool < top_k:
        raise ValueError("rerank_pool must cover top_k")
    return pool


def rerank_visible(question, hits, top_k):
    if not hits:
        return []
    with stage("rerank"):
        ranked_hits = reranker.rerank(question, hits, top_k)
        check_sources(ranked_hits)
    return ranked_hits


def search(question: str, top_k: int = 3, strategy: str = "vector", *,
           dense_k: int | None = None, bm25_k: int | None = None, rrf_k: int = DEFAULT_K,
           rerank: bool = False, rerank_pool: int | None = None, max_distance: float | None = None) -> list[dict]:
    pool = pool_size(top_k, rerank, rerank_pool)
    hits = _recall(question, pool, strategy, dense_k, bm25_k, rrf_k)
    if strategy in ("dense", "vector") and max_distance is not None:
        hits = [h for h in hits if h["distance"] <= max_distance]
    return rerank_visible(question, hits, top_k) if rerank else hits


def _recall(question, top_k, strategy, dense_k, bm25_k, rrf_k):
    """Search unfiltered rankings. Missing hybrid depths inherit the final limit."""
    dense_k = top_k if dense_k is None else dense_k
    bm25_k = top_k if bm25_k is None else bm25_k
    if any(type(n) is not int or n < 1 for n in (top_k, dense_k, bm25_k, rrf_k)):
        raise ValueError("Retrieval limits and rrf_k must be positive integers")
    if strategy == "bm25":
        return keywords.search(question, top_k)
    if strategy in ("dense", "vector"):
        return _dense(question, top_k, strategy)
    if strategy != "hybrid" or not isinstance(question, str) or not question.strip():
        raise ValueError("Invalid hybrid search")

    snapshot = catalog.visibility()
    routes, failed = {}, []
    for name, retrieve, limit in (("dense", _dense, dense_k), ("bm25", keywords.search, bm25_k)):
        try:
            routes[name] = retrieve(question, limit)
        except Exception as exc:
            if isinstance(exc, ServiceError) and exc.code == "VERSION_CONFLICT":
                raise
            logging.getLogger("rag").warning("retrieval_failed route=%s error=%s", name, type(exc).__name__)
            routes[name] = []
            failed.append(name)
    # An empty surviving route cannot establish that the other index has no evidence.
    if failed and not any(routes.values()):
        raise ServiceError("RETRIEVAL_UNAVAILABLE")
    hits = fuse(**routes, k=rrf_k, top_k=top_k)
    # Never fuse lists across a publication or deletion, even in degraded mode.
    if snapshot != catalog.visibility():
        raise ServiceError("VERSION_CONFLICT")
    if failed:
        for hit in hits:
            hit["failed_routes"] = failed
    return hits


def check_sources(chunks):
    """Reject a generated answer if publication changed its evidence during generation."""
    active, hidden = catalog.visibility()
    allowed = {v for _, _, v in active}
    hidden = {name.casefold() for name in hidden}
    for chunk in chunks:
        version = chunk.get("version_id")
        if (version and version not in allowed) or (not version and _shadowed(chunk, hidden)):
            raise ServiceError("VERSION_CONFLICT")
