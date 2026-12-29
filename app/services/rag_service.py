from app.core.exceptions import model_call
from app.services.retriever import check_sources, pool_size, rerank_visible, retrieve_chunks, search
from app.services.rrf import DEFAULT_K
from app.services.rejection import decide, policy_for
from app.services.prompt_builder import build_messages
from app.services.llm import generate_answer
from app.core.timing import stage
from app.services.citation import validate_citations
from app.services.document_metadata import ranked, source_metadata


def _select(question, top_k, strategy, dense_k, bm25_k, rrf_k, rerank, rerank_pool, rejection):
    policy, threshold = policy_for(strategy, rerank, rejection)
    if strategy in ("vector", "dense"):
        # Keep the original per-chunk distance filter before optional vector reranking.
        pool = pool_size(top_k, rerank, rerank_pool)
        raw = retrieve_chunks(question=question, top_k=pool, max_distance=None)
        chunks, decision = decide(raw, policy, threshold)
        if strategy == "dense" or rerank:
            chunks = [ranked(c, rank, c["distance"], strategy) for rank, c in enumerate(chunks, 1)]
        if rerank and chunks:
            chunks = rerank_visible(question, chunks, top_k)
            decision["rerank_fallback"] = chunks[0].get("rerank_reason")
    else:
        raw = search(question, top_k, strategy, dense_k=dense_k, bm25_k=bm25_k, rrf_k=rrf_k,
                     rerank=rerank, rerank_pool=rerank_pool)
        chunks, decision = decide(raw, policy, threshold)

    if raw and raw[0].get("failed_routes"):
        decision["failed_routes"] = raw[0]["failed_routes"]

    return chunks, decision


def _sources(chunks, include_evidence):
    retrieved_sources = []

    for i, chunk in enumerate(chunks, start=1):

        source = {
            "reference_id": i,
            **source_metadata(chunk),
            "distance": chunk.get("distance"),
            **{key: chunk[key] for key in ("chunk_id", "rank", "retriever", "raw_score",
                                           "rrf_score", "routes", "failed_routes", "pre_rerank_rank",
                                           "rerank_status", "rerank_reason", "rerank_score", "rerank_tokens",
                                           "rerank_original_tokens", "rerank_truncated") if key in chunk},
        }

        if include_evidence:
            source["text"] = chunk["text"]
        retrieved_sources.append(source)
    return retrieved_sources


def ask_question(
    question: str,
    top_k: int = 3,
    strategy: str = "vector",
    *, dense_k: int | None = None, bm25_k: int | None = None, rrf_k: int = DEFAULT_K,
    rerank: bool = False, rerank_pool: int | None = None,
    rejection: dict | None = None, include_evidence: bool = False,
) -> dict:
    """
    根据知识库中的文档回答用户问题。
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("用户问题不能为空")

    question = question.strip()

    with stage("retrieval"):
        chunks, decision = _select(question, top_k, strategy, dense_k, bm25_k, rrf_k,
                                   rerank, rerank_pool, rejection)

    # The API supplies options even for defaults. Preserve legacy direct-call return keys.
    diagnostics = {"rejection": decision} if rejection is not None else {}

    # Failures of the scoring service are not evidence of a knowledge gap.
    if not chunks:
        unavailable = decision["reason"] in ("rerank_unavailable", "score_unavailable")
        if unavailable or decision.get("failed_routes"):
            answer = "检索或评分服务暂时不可用，无法确认资料是否充分，请稍后重试。"
        else:
            answer = "当前知识库中没有足够的相关资料，无法回答该问题。"
        return {
            **diagnostics,
            "question": question,
            "answer": answer,
            "retrieved_sources": [],
            "cited_sources": [],
            "invalid_citations": [],
            "model": None,
            "usage": None,
            "llm_called": False
        }

    messages = build_messages(
        question=question,
        chunks=chunks
    )

    with stage("chat"), model_call("CHAT_ERROR"):
        llm_result = generate_answer(messages)
    check_sources(chunks)

    retrieved_sources = _sources(chunks, include_evidence)
    citation_result = validate_citations(
        answer=llm_result["answer"],
        retrieved_sources=retrieved_sources
    )

    return {
        **diagnostics,
        "question": question,
        "answer": llm_result["answer"],
        "retrieved_sources": retrieved_sources,
        "cited_sources": citation_result["cited_sources"],
        "invalid_citations": citation_result["invalid_citations"],
        "model": llm_result["model"],
        "usage": llm_result["usage"],
        "llm_called": True
    }
