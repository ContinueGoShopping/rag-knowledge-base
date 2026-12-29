"""Offline development replay of cached dense, BM25 and RRF rankings at multiple depths."""
import hashlib
import json
import os
from datetime import datetime, timezone
from statistics import fmean
from time import perf_counter
from uuid import uuid4

import numpy as np

from app.services.bm25 import BM25Index
from app.services.rrf import TIE_BREAK, fuse
from .bm25 import BASELINE, ROOT
from .metrics import Candidate, score_case
from .query_vectors import CACHE, digest, frozen_inputs, query_plan
from .rrf import changes, metrics, read_keywords

DEPTHS = (3, 5, 10, 20)
TOP_K, RRF_K = 3, 60


def compare_top3(old, new):
    """Report both rank differences and numeric drift for common IDs."""
    changes, deltas = [], []
    positions = 0
    for before, after in zip(old, new, strict=True):
        prior = {c["chunk_id"]: c["score"] for c in before["candidates"]}
        current = {c["chunk_id"]: c["raw_score"] for c in after}
        deltas.extend(abs(prior[k] - current[k]) for k in prior.keys() & current.keys())
        positions += sum(x == y for x, y in zip(prior, current))
        if list(prior) != list(current):
            changes.append(dict(id=before["id"], historical=prior, rebuilt=current))
    return dict(exact_rankings=len(old)-len(changes), questions=len(old), same_positions=positions,
                differences=changes, max_shared_score_delta=max(deltas, default=None),
                shared_scores_changed=sum(x != 0 for x in deltas))


def dense_replay(cases, chunks, vectors, queries, old):
    os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
    import chromadb
    expected = json.loads((BASELINE / "summary.json").read_bytes())["parameters"]
    ids = [c["id"] for c in chunks]
    matrix = np.asarray(vectors, dtype=np.float32)
    rankings, audit = {}, {}
    with chromadb.EphemeralClient() as db:
        coll = db.create_collection("depth_" + uuid4().hex, embedding_function=None,
                                    configuration={"hnsw": {"space": "l2"}})
        hnsw = coll.configuration["hnsw"]
        if any(hnsw[k] != v for k, v in expected["hnsw"].items()):
            raise ValueError("Frozen HNSW parameters differ")
        coll.upsert(ids=ids, embeddings=vectors, documents=[c["text"] for c in chunks],
                    metadatas=[dict(source=c["doc_id"], start_char=c["start_char"],
                                    end_char=c["end_char"], chunk_index=c["chunk_index"]) for c in chunks])
        for depth in DEPTHS:
            rows, mismatches, prefix_changes = [], [], []
            for i, case in enumerate(cases):
                vector = queries[case["id"]]
                started = perf_counter()
                found = coll.query(query_embeddings=[vector], n_results=depth, include=["distances"])
                hits = [dict(chunk_id=cid, rank=j, raw_score=float(dist))
                        for j, (cid, dist) in enumerate(zip(found["ids"][0], found["distances"][0], strict=True), 1)]
                rows.append((hits, (perf_counter() - started)*1000))
                distances = np.sum((matrix - np.asarray(vector, dtype=np.float32))**2, axis=1)
                exact_ids = [ids[p] for p in np.argsort(distances, kind="stable")[:depth]]
                if exact_ids != found["ids"][0]:
                    mismatches.append(dict(id=case["id"], exact=exact_ids))
                if depth > TOP_K and found["ids"][0][:TOP_K] != [h["chunk_id"] for h in rankings[TOP_K][i][0]]:
                    prefix_changes.append(case["id"])
            rankings[depth] = rows
            audit[depth] = dict(differ_from_brute_force=mismatches, changed_top3=prefix_changes)
            if depth == TOP_K:
                historical = compare_top3(old, [hits for hits, _ in rows])
                print("Rebuilt vs frozen Top-3:", historical["exact_rankings"], "/", len(cases),
                      "max shared distance delta", historical["max_shared_score_delta"], flush=True)
        db.delete_collection(coll.name)
    return rankings, dict(chromadb=chromadb.__version__, hnsw=hnsw, historical=historical, by_depth=audit)


def score(case, hits, chunks, elapsed):
    candidates = []
    for h in hits:
        chunk = chunks[h["chunk_id"]]
        candidates.append(Candidate(chunk["doc_id"], chunk["start_char"], chunk["end_char"],
                                    h["raw_score"], h["chunk_id"]))
    row = score_case(case, candidates, len(hits) or 1, lambda _: True)
    if len(row["candidates"]) != len(hits):
        raise ValueError("Unexpected duplicate source span")
    for c, h in zip(row["candidates"], hits, strict=True):
        if "routes" in h:
            c.update(routes=h["routes"], rrf_score=h["rrf_score"])
    top = score_case(case, candidates, TOP_K, lambda _: True)
    return dict(top, latency_ms=elapsed, ranking=row["candidates"])


def coverage(rows, cutoff=None):
    """Count each annotated evidence unit once. Short lists are never padded."""
    positive = [r for r in rows if r["answerable"]]
    n = sum(len(r["evidence"]) for r in positive)
    found, recalls, unmatched = 0, [], 0
    for row in positive:
        hits = row["ranking"][:cutoff]
        covered = {i for hit in hits for i in hit["evidence_indices"]}
        found += len(covered)
        recalls.append(len(covered) / len(row["evidence"]))
        unmatched += sum(not c["evidence_indices"] for c in hits)
    return dict(covered=found, total=n, fraction=found/n if n else None,
                macro_recall=fmean(recalls) if recalls else None, fully_covered=recalls.count(1),
                unlabelled_chunks_on_answerable=unmatched,
                mean_candidates=fmean(len(r["ranking"][:cutoff]) for r in rows))


def run():
    version, cases, chunks, vectors, old, dense_hash = frozen_inputs()
    config, queries, missing, attempts, _ = query_plan(CACHE, cases, version)
    if missing:
        raise ValueError("Incomplete development cache. Offline replay cannot fetch embeddings")
    lookup = {c["id"]: c for c in chunks}
    dense, audit = dense_replay(cases, chunks, vectors, queries, old)
    old_bm, keyword_hash = read_keywords(cases, version, dense_hash, lookup)
    index = BM25Index(chunks)
    keywords = []
    for q in cases:
        start = perf_counter()
        hits = index.search(q["question"], max(DEPTHS))
        keywords.append((hits, (perf_counter()-start)*1000))
    keyword_audit = compare_top3(old_bm, [r[:TOP_K] for r, _ in keywords])
    if keyword_audit["differences"]:
        raise ValueError("BM25 rankings changed")

    groups = {"dense": [], "bm25": [], **{f"rrf_{d}": [] for d in DEPTHS}}
    details = []
    for i, case in enumerate(cases):
        right, kw_ms = keywords[i]
        keyword = score(case, right, lookup, kw_ms)
        groups["bm25"].append(keyword)
        record = dict(case, bm25=keyword["ranking"], depths={})
        for depth in DEPTHS:
            left, dense_ms = dense[depth][i]
            dense_row = score(case, left, lookup, dense_ms)
            if depth == TOP_K:
                groups["dense"].append(dense_row)
            start = perf_counter()
            fused = fuse(left, right[:depth], k=RRF_K, top_k=2*depth)
            row = score(case, fused, lookup, (perf_counter()-start)*1000)
            groups[f"rrf_{depth}"].append(row)
            record["depths"][depth] = dict(dense=dense_row["ranking"], bm25_count=min(depth, len(right)),
                                           fused=row["ranking"], recall_at_3=row["recall"], hit_at_3=row["hit"],
                                           reciprocal_rank_at_3=row["reciprocal_rank"])
        details.append(record)

    stats = {}
    for name, rows in groups.items():
        stats[name] = dict(metrics(rows), vs_dense=changes(groups["dense"], rows),
                           vs_rrf3=changes(groups["rrf_3"], rows), top3=coverage(rows, TOP_K))
        if name.startswith("rrf_"):
            stats[name].update(union=coverage(rows), cutoffs={k: coverage(rows, k) for k in (5, 10, 20)})
    costs = [r["usage"] for r in map(json.loads, CACHE.read_bytes().splitlines()) if r["event"] == "success"]
    tokens = [c["total_tokens"] for c in costs]
    summary = dict(config, created_utc=datetime.now(timezone.utc).isoformat(), mode="offline",
                   parameters=dict(documents=30, chunks=len(chunks), chunker="fixed", chunk_size=500,
                                   overlap=100, metric="squared_l2", depths=DEPTHS, top_k=TOP_K,
                                   rrf_k=RRF_K, tie_break=TIE_BREAK, distance_gate=None),
                   cache=dict(query_attempts=attempts, queries=len(queries), batches=[x["inputs"] for x in costs],
                              total_tokens=sum(tokens) if None not in tokens else None,
                              sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest()),
                   dense_sha256=dense_hash, bm25_sha256=keyword_hash, dense_audit=audit,
                   bm25_audit=keyword_audit, groups=stats, replay_api_calls=0,
                   document_vectors_sha256=hashlib.sha256((BASELINE/"requests.jsonl").read_bytes()).hexdigest(),
                   ordered_chunks=[dict(id=c["id"], text_sha256=digest(c["text"])) for c in chunks])
    return summary, details


def main():
    summary, details = run()
    folder = ROOT / datetime.now(timezone.utc).strftime("retrieval_depth_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(exist_ok=False)
    with (folder / "results.jsonl").open("x", encoding="utf8") as out:
        for row in details:
            out.write(json.dumps(row, allow_nan=False, ensure_ascii=False)+"\n")
    with (folder / "summary.json").open("x", encoding="utf8") as out:
        json.dump(summary, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(folder.name)


if __name__ == "__main__":
    main()
