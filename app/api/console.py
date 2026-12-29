"""HTTP presentation adapters. Keep model inputs and diagnostics in a single request."""
import os
from time import perf_counter

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import api_key
from app.core.exceptions import ConfigurationError, ModelTimeout, ServiceError
from app.core.timing import measure, request_trace
from app.schemas.rag import AskRequest
from app.services import catalog, retriever
from app.services.rag_service import ask_question
from app.services.rrf import DEFAULT_K, fuse

router = APIRouter(prefix="/console", tags=["演示"])


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(strict=True, min_length=1, max_length=2000)
    top_k: int = Field(default=3, strict=True, ge=1, le=20)


def elapsed(start):
    return (perf_counter() - start) * 1000


@router.get("/status")
def status():
    ready = bool(api_key())
    return dict(embedding=ready, chat=ready and bool(os.getenv("ZHIPU_CHAT_MODEL", "").strip()))


@router.get("/documents")
def list_documents():
    return catalog.list_documents()


@router.post("/compare")
def compare(body: Comparison):
    """Retrieve once per route. No chat, no query vector persisted across requests."""
    start = perf_counter()
    snapshot = catalog.visibility()
    depth = retriever.pool_size(body.top_k, True, None)
    times, failures, hits = {}, {}, {}
    for name in ("dense", "bm25"):
        try:
            hits[name] = measure(times, name, retriever.search, body.question, depth, name)
        except (ServiceError, ModelTimeout, ConfigurationError) as exc:
            if isinstance(exc, ServiceError) and exc.code == "VERSION_CONFLICT":
                raise
            failures[name] = getattr(exc, "code", "MODEL_TIMEOUT" if isinstance(exc, ModelTimeout)
                                     else "EMBEDDING_ERROR" if name == "dense" else "BM25_UNAVAILABLE")
            hits[name] = []
    if failures and not any(hits.values()):
        raise ServiceError("RETRIEVAL_UNAVAILABLE")
    pool = measure(times, "rrf", fuse, **hits, k=DEFAULT_K, top_k=depth)
    hits["rrf"] = pool
    hits["reranked"] = (measure(times, "rerank", retriever.rerank_visible, body.question, pool, depth)
                        if pool else [])
    if snapshot != catalog.visibility():
        raise ServiceError("VERSION_CONFLICT")
    return dict(question=body.question, top_k=body.top_k, depth=depth, candidates=hits,
                failures=failures, timings=dict(times, total=elapsed(start)))


@router.post("/ask")
def ask(body: AskRequest):
    """Expose the exact prompt chunks, including legacy text, without a second search."""
    start = perf_counter()
    with request_trace() as trace:
        result = ask_question(**body.model_dump(), include_evidence=True)
    timings = {k: trace[k] for k in ("rerank", "chat") if k in trace}
    timings["search"] = trace["retrieval"] - timings.get("rerank", 0)
    timings["total"] = elapsed(start)
    result["cited_ids"] = [s["reference_id"] for s in result.pop("cited_sources")]
    if not result["llm_called"]:
        result["answer"] = None
    return dict(result, timings=timings)
