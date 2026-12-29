"""Reproduce V2 development comparisons entirely offline. Writes a fresh run directory."""
import json
import os
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np

from app.services.bm25 import BM25Index, B, K1
from app.services.reranker import MODEL, MODEL_DIR, REVISION, OnnxScorer, Reranker
from app.services.rrf import TIE_BREAK, fuse
from .ablation_cache import ARMS, CACHE, CONFIG, LOG, OUTPUT, digest, inputs, plan
from .bm25 import BASELINE
from .chunk_quality import analyze_chunks
from .rejection import GRIDS, decision, scan, select, summarize, validate_reranked
from .rerank import HASHES, sha
from .retrieval_depth import score
from .rrf import changes, metrics

POOL, K, RRF_K = 5, 3, 60
ORDER = ("recall_at_k", "multi_rate", "hit_at_k", "mrr_at_k", "hit_at_1")


def dense(cases, chunks, cache):
    """Use independent collections and query K and pool separately, as in serving."""
    if not cases or any(q["split"] != "dev" for q in cases):
        raise ValueError("Only the development split may be searched")
    os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
    import chromadb

    ids = [c["id"] for c in chunks]
    vectors = [cache[digest(c["text"])] for c in chunks]
    matrix = np.array(vectors, dtype=np.float32)
    result, drift = [], []
    with chromadb.EphemeralClient() as db:
        coll = db.create_collection("reviewed_" + uuid4().hex, embedding_function=None,
                                    configuration={"hnsw": {"space": "l2"}})
        hnsw = coll.configuration["hnsw"]
        coll.upsert(ids=ids, embeddings=vectors, documents=[c["text"] for c in chunks])
        for q in cases:
            v = cache[digest(q["question"].strip())]
            exact = np.sum((matrix - np.array(v, dtype=np.float32)) ** 2, axis=1)
            order = [ids[i] for i in np.argsort(exact, kind="stable")[:POOL]]
            routes = {}
            for limit in (K, POOL):
                hits = coll.query(query_embeddings=[v], n_results=limit, include=["distances"])
                found = hits["ids"][0]
                if found != order[:limit]:
                    drift.append(dict(id=q["id"], limit=limit, exact=order[:limit], found=found))
                routes[limit] = [dict(chunk_id=key, rank=i, raw_score=float(d))
                                 for i, (key, d) in enumerate(zip(found, hits["distances"][0], strict=True), 1)]
            result.append(routes)
        db.delete_collection(coll.name)
    return result, dict(chromadb=chromadb.__version__, hnsw=hnsw, brute_force_differences=drift)


def comparison(cases, chunks, routes, engine):
    if not cases or any(q["split"] != "dev" for q in cases):
        raise ValueError("Only the development split may be scored")
    lookup = {c["id"]: c for c in chunks}
    index = BM25Index(chunks)
    groups = {s: [] for s in ("dense", "bm25", "rrf", "reranked")}
    records = []
    for q, vectors in zip(cases, routes, strict=True):
        kw = [dict(chunk_id=h["chunk_id"], raw_score=h["raw_score"], rank=h["rank"])
              for h in index.search(q["question"], POOL)]
        pool = fuse(vectors[POOL], kw, k=RRF_K, top_k=POOL)
        for h in pool:
            h["text"] = lookup[h["chunk_id"]]["text"]
        after = engine.rerank(q["question"], pool, POOL)
        if len(after) != POOL or any(h["rerank_status"] != "ok" for h in after):
            raise RuntimeError("Reranking failed, no fallback metrics")
        rankings = {}
        for name, hits in (("dense", vectors[K]), ("bm25", kw), ("rrf", pool), ("reranked", after)):
            if name == "reranked":
                hits = [dict(h, raw_score=h["rerank_score"]) for h in hits]
            row = score(q, hits, lookup, 0)
            groups[name].append(row)
            rankings[name] = row["ranking"]
            for item, h in zip(rankings[name], hits, strict=True):
                item["distance" if name == "dense" else "raw_score"] = item["score"]
                if name == "reranked":
                    item.update({k: v for k, v in h.items() if k.startswith("rerank_") or k == "pre_rerank_rank"})
        validate_reranked(rankings["rrf"], rankings["reranked"])
        group = "answerable" if q["answerable"] else {"不足": "insufficient", "无关": "unrelated"}[q["type"]]
        records.append(dict(q, candidates=rankings, group=group, decisions={}))
    sweeps = {name: scan(records, name) for name in GRIDS}
    chosen = {name: select(t, name, cap=.05)["threshold"] for name, t in sweeps.items()}
    policies = {
        "original": ("dense", "dense_distance", .65),
        "prior_dense": ("dense", "dense_distance", .48),
        "calibrated_dense": ("dense", "dense_distance", chosen["dense_distance"]),
        "bm25_empty": ("bm25", "empty_only", None),
        "hybrid_empty": ("rrf", "empty_only", None),
        "reranked_empty": ("reranked", "empty_only", None),
        "prior_logit": ("reranked", "rerank_logit", -2.5),
        "calibrated_logit": ("reranked", "rerank_logit", chosen["rerank_logit"]),
    }
    gates = {}
    for key, (route, policy, threshold) in policies.items():
        for row in records:
            row["decisions"][key] = decision(row, route, policy, threshold)
        gates[key] = dict(summarize([r["decisions"][key] for r in records]),
                          route=route, policy=policy, threshold=threshold)
    report = dict(metrics={name: metrics(rows) for name, rows in groups.items()}, gates=gates,
                  rerank_changes=changes(groups["rrf"], groups["reranked"]),
                  truncated=sum(h["rerank_truncated"] for q in records for h in q["candidates"]["reranked"]))
    # The gate helper uses group for its three populations. Preserve the original
    # dataset group for leakage checks when publishing the experiment.
    for row, case in zip(records, cases, strict=True):
        row["rejection_group"] = row["group"]
        row["group"] = case["group"]
    return report, records, sweeps


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_json(path, value):
    with path.open("x", encoding="utf8") as out:
        json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)


def run():
    cases, arms, base, tasks = inputs()
    cache, pending, cost = plan(LOG, tasks, base)
    if pending or any(sha(MODEL_DIR / f) != h for f, h in HASHES.items()):
        raise ValueError("Incomplete vector cache or unverified reranker")
    folder = OUTPUT / datetime.now(timezone.utc).strftime("dev_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(exist_ok=False)
    summary = dict(CONFIG, mode="offline_cached_real", replay_api_calls=0, cost=cost, top_k=K,
                   dense_k=POOL, bm25_k=POOL, rrf_k=RRF_K, ties=TIE_BREAK, distance="squared_l2",
                   bm25=dict(k1=K1, b=B), reranker=dict(model=MODEL, revision=REVISION, hashes=HASHES,
                   pool=POOL, max_tokens=512, batch_size=5, threads=4, provider="CPUExecutionProvider"),
                   cache_sha256=dict(v1_queries=sha(CACHE), v1_documents=sha(BASELINE / "requests.jsonl"),
                                     delta=sha(LOG)), ablation={}, comparisons={}, selection_order=ORDER)
    candidates = {}
    for name, chunks in arms.items():
        routes, audit = dense(cases, chunks, cache)
        candidates[name] = routes
        lookup = {c["id"]: c for c in chunks}
        scored = [score(q, r[K], lookup, 0) for q, r in zip(cases, routes, strict=True)]
        stats = metrics(scored)
        strategy, size, overlap = ARMS[name]
        summary["ablation"][name] = dict(strategy=strategy, chunk_size=size, overlap=overlap,
            metrics=stats, quality=analyze_chunks(chunks, cases), audit=audit)
        write_rows(folder / f"chunks_{name}.jsonl", chunks)
        write_rows(folder / f"dense_{name}.jsonl",
                   (dict(id=q["id"], split="dev", top3=s["ranking"], pool=r[POOL], recall=s["recall"],
                         hit=s["hit"], reciprocal_rank=s["reciprocal_rank"])
                    for q, r, s in zip(cases, routes, scored, strict=True)))
        print(name, stats, "exact differences", len(audit["brute_force_differences"]), flush=True)

    winner = max(arms, key=lambda a: tuple(summary["ablation"][a]["metrics"][m] for m in ORDER))
    summary["dense_winner"] = winner
    engine = Reranker(loader=lambda: OnnxScorer(MODEL_DIR))
    for name in dict.fromkeys(("A", winner)):
        result, rows, sweeps = comparison(cases, arms[name], candidates[name], engine)
        if result["metrics"]["dense"] != summary["ablation"][name]["metrics"]:
            raise ValueError("Inconsistent dense result")
        summary["comparisons"][name] = result
        write_rows(folder / f"results_{name}.jsonl", rows)
        write_json(folder / f"thresholds_{name}.json", sweeps)
        print(name, result["metrics"], flush=True)
    write_json(folder / "summary.json", summary)
    print(folder.name)


if __name__ == "__main__":
    run()
