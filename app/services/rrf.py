"""Reciprocal rank fusion of two ordered, unfiltered candidate lists."""
from math import fsum

DEFAULT_K = 60
TIE_BREAK = ("best_rank", "chunk_id", "document_id", "version_id")


def identity(hit):
    # The legacy collection already has unique IDs. Managed IDs also carry a version.
    return (hit["chunk_id"], hit.get("document_id") or "", hit.get("version_id") or "")


def fuse(dense, bm25, *, k=DEFAULT_K, top_k=3):
    """Keep original 1-based positions, counting only the best occurrence per route."""
    if any(type(v) is not int or v < 1 for v in (k, top_k)):
        raise ValueError("k and top_k must be positive integers")
    combined = {}
    for name, hits in (("dense", dense), ("bm25", bm25)):
        for position, hit in enumerate(hits, 1):
            rank = hit.get("rank", position)
            if type(rank) is not int or rank < 1:
                raise ValueError("Ranks must start at one")
            key = identity(hit)
            if key not in combined:
                combined[key] = dict(hit, routes={}, retriever="hybrid")
            routes = combined[key]["routes"]
            if name not in routes or rank < routes[name]["rank"]:
                routes[name] = dict(rank=rank, raw_score=hit["raw_score"])

    def order(hit):
        best = min(route["rank"] for route in hit["routes"].values())
        return (-hit["rrf_score"], best, *identity(hit))

    for hit in combined.values():
        routes = hit["routes"]
        score = fsum(1 / (k + route["rank"]) for route in routes.values())
        hit.update(rrf_score=score, raw_score=score)
        if "dense" in routes:
            hit["distance"] = routes["dense"]["raw_score"]
    ordered = sorted(combined.values(), key=order)[:top_k]
    for rank, hit in enumerate(ordered, 1):
        hit["rank"] = rank
    return ordered
