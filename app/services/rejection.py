"""Pre-generation admission rules. Only dense distance filters individual candidates."""
import math
import os

from app.core.exceptions import ConfigurationError


def validate_policy(strategy, rerank, options):
    for key, applicable in (
        ("dense_max_distance", strategy in ("dense", "vector")),
        ("bm25_min_score", strategy == "bm25" and not rerank),
        ("rerank_min_score", strategy == "hybrid" and rerank),
    ):
        if options.get(key) is not None and not applicable:
            raise ValueError(f"{key} is incompatible with this retrieval strategy")


def policy_for(strategy, rerank, options):
    """Only the pure vector path has an implicit threshold."""
    options = options or {}
    validate_policy(strategy, rerank, options)
    if not options.get("enabled", True):
        return "empty_only", None
    if strategy in ("dense", "vector"):
        limit = options.get("dense_max_distance")
        if limit is None:
            try:
                limit = float(os.getenv("RAG_MAX_DISTANCE", "0.65"))
                if not math.isfinite(limit) or limit < 0:
                    raise ValueError
            except ValueError:
                raise ConfigurationError("RAG_MAX_DISTANCE 必须是非负有限数值") from None
        return "dense_distance", limit
    if options.get("rerank_min_score") is not None:
        return "rerank_logit", options["rerank_min_score"]
    if options.get("bm25_min_score") is not None:
        return "bm25_score", options["bm25_min_score"]
    return "empty_only", None


def decide(hits, policy, threshold=None):
    """Apply exactly the same comparisons in evaluation and serving. Ties pass."""
    fields = {"dense_distance": "distance", "bm25_score": "raw_score", "rerank_logit": "rerank_score"}
    if policy != "empty_only":
        if policy not in fields or type(threshold) not in (int, float) or not math.isfinite(threshold):
            raise ValueError("Invalid rejection policy or threshold")
        if policy != "rerank_logit" and threshold < 0:
            raise ValueError("Negative threshold outside reranker")
    elif threshold is not None:
        raise ValueError("Empty-only policy does not use a threshold")

    best, reason = None, None
    kept = hits
    if not hits:
        reason = "no_candidates"
    elif policy == "rerank_logit" and any(c.get("rerank_status") != "ok" for c in hits):
        # A fallback rank or RRF score cannot be compared with a Cross-Encoder logit.
        kept, reason = [], "rerank_unavailable"
    elif policy in fields:
        values = [c.get(fields[policy]) for c in hits]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            kept, reason = [], "score_unavailable"
        elif policy == "dense_distance":
            best = min(values)
            kept = [c for c, value in zip(hits, values) if value <= threshold]
            if not kept:
                reason = "distance_above_limit"
        else:
            best = max(values)
            if best < threshold:
                kept = []
                reason = "rerank_below_limit" if policy == "rerank_logit" else "bm25_below_limit"
    return kept, dict(policy=policy, threshold=threshold, best_score=best, rejected=not kept,
                      reason=reason, candidates=len(hits), retained=len(kept),
                      rerank_fallback=next((h.get("rerank_reason") for h in hits
                                            if h.get("rerank_status") == "fallback"), None))
