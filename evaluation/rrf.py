"""Replay frozen, unfiltered development rankings. No model client or business store."""
import hashlib
import json
from datetime import datetime, timezone
from statistics import fmean
from time import perf_counter_ns

from app.services.rrf import TIE_BREAK, fuse
from .bm25 import BASELINE, ROOT, K, compare, evidence, ranking, read_dense
from .chunk_quality import build_chunks
from .dataset import load_dataset
from .metrics import Candidate, percentile, score_case

KEYWORDS = ROOT / "bm25_dev_20261227T154844750712Z"
CONSTANTS = (10, 30, 60)


def read_keywords(cases, version, vector_digest, chunks):
    summary = json.loads((KEYWORDS / "summary.json").read_bytes())
    required = dict(chunker="fixed", chunk_size=500, overlap=100, k=K, chunks=len(chunks))
    if (summary["dataset_sha256"] != version or summary["vector_results_sha256"] != vector_digest
            or summary["split"] != "dev" or not required.items() <= summary["parameters"].items()):
        raise ValueError("BM25 run does not match the frozen baseline")
    data = (KEYWORDS / "results.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != {q["id"] for q in cases}:
        raise ValueError("BM25 development IDs differ")
    checked = []
    for case in cases:
        row = by_id[case["id"]]
        if any(row[key] != value for key, value in case.items()):
            raise ValueError("Changed BM25 case")
        candidates = []
        for rank, c in enumerate(row["candidates"], 1):
            chunk = chunks[c["chunk_id"]]
            if (rank != c["rank"] or rank > K or c["text"] != chunk["text"] or
                    (c["doc_id"], c["start"], c["end"]) !=
                    (chunk["doc_id"], chunk["start_char"], chunk["end_char"])):
                raise ValueError("Changed BM25 candidate")
            candidates.append(Candidate(c["doc_id"], c["start"], c["end"], c["score"], c["chunk_id"]))
        scored = score_case(case, candidates, K, lambda _: True)
        checked.append(dict(scored, latency_ms=row["latency_ms"]))
    if ranking(checked) != summary["comparison"]["bm25"]:
        raise ValueError("Frozen BM25 metrics differ")
    return checked, hashlib.sha256(data).hexdigest()


def replay(case, dense, bm25, constant):
    def hits(row):
        return [dict(chunk_id=c["chunk_id"], document_id=c["doc_id"], start=c["start"], end=c["end"],
                     rank=c["rank"], raw_score=c["score"]) for c in row["candidates"]]

    left, right = hits(dense), hits(bm25)
    start = perf_counter_ns()
    top = fuse(left, right, k=constant, top_k=K)
    elapsed = (perf_counter_ns() - start) / 1e6
    # Save the tail as well so displaced evidence can be traced. Exclude it from timing and scoring.
    full = fuse(left, right, k=constant, top_k=2*K)
    if full[:K] != top:
        raise ValueError("Inconsistent fusion ordering")
    candidates = [Candidate(h["document_id"], h["start"], h["end"], h["rrf_score"], h["chunk_id"])
                  for h in top]
    result = score_case(case, candidates, K, lambda _: True)
    indices = {c["chunk_id"]: c["evidence_indices"] for r in (dense, bm25) for c in r["candidates"]}
    for h in full:
        h["evidence_indices"] = indices[h["chunk_id"]]
    return dict(result, latency_ms=elapsed, full_ranking=full)


def metrics(rows):
    multi = [r for r in rows if len(r["evidence"]) > 1]
    complete = sum(r["recall"] == 1 for r in multi)
    return dict(ranking(rows), questions=len(rows), answerable=sum(r["answerable"] for r in rows),
                evidence_covered=sum(len(evidence(r)) for r in rows),
                evidence_total=sum(len(r["evidence"]) for r in rows), multi_count=len(multi),
                multi_complete=complete, multi_rate=complete / len(multi) if multi else None)


def changes(base, rows):
    pairs = [(a, b) for a, b in zip(base, rows, strict=True) if a["answerable"]]
    return dict(gained_hit=[a["id"] for a, b in pairs if a["hit"] < b["hit"]],
                lost_hit=[a["id"] for a, b in pairs if a["hit"] > b["hit"]],
                lost_evidence=[a["id"] for a, b in pairs if evidence(a) - evidence(b)],
                gained_evidence=[a["id"] for a, b in pairs if evidence(b) - evidence(a)],
                gained_first=[a["id"] for a, b in pairs if a["reciprocal_rank"] < 1 == b["reciprocal_rank"]],
                lost_first=[a["id"] for a, b in pairs if a["reciprocal_rank"] == 1 > b["reciprocal_rank"]])


def cache_audit():
    records = [json.loads(line) for line in (BASELINE / "requests.jsonl").read_bytes().splitlines()]
    queries = [r for r in records if r.get("event") == "query"]
    docs = [v for r in records if r.get("event") == "index" for v in r["vectors"]]
    if len(queries) != 70 or any((set(q) != {"event", "usage", "row"}) for q in queries):
        raise ValueError("Review changed query cache format before replay")
    return dict(status="skipped", reason="Top-3 only, no query vectors stored",
                document_vectors=len(docs), query_vectors=0, needed_queries=len(queries),
                requests_batch_8=(len(queries)+7)//8,
                historical_query_tokens=sum(q["usage"]["total_tokens"] for q in queries))


def run():
    documents, cases, version = load_dataset()
    cases = [q for q in cases if q["split"] == "dev"]
    if len(cases) != 70:
        raise ValueError("Expected the frozen 70 development questions")
    chunks = {c["id"]: c for c in build_chunks(documents, "fixed", 500, 100)}
    dense, dense_hash = read_dense(BASELINE, version, cases, chunks)
    bm25, keyword_hash = read_keywords(cases, version, dense_hash, chunks)
    pairs = list(zip(dense, bm25, strict=True))
    groups = {"dense": dense, "bm25": bm25}
    for k in CONSTANTS:
        groups[f"rrf_{k}"] = [replay(q, d, b, k) for q, (d, b) in zip(cases, pairs, strict=True)]
    stats = {}
    for name, rows in groups.items():
        entry = dict(metrics(rows), vs_dense=changes(dense, rows),
                     by_type={t: metrics([r for r in rows if r["type"] == t])
                              for t in sorted({q["type"] for q in cases})})
        if name.startswith("rrf_"):
            times = [r["latency_ms"] for r in rows]
            entry["rrf_only_ms"] = dict(mean=fmean(times), p50=percentile(times, .5), p95=percentile(times, .95))
        stats[name] = entry
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(), mode="offline", split="dev",
                   dataset_sha256=version, dense_source=BASELINE.name, dense_sha256=dense_hash,
                   bm25_source=KEYWORDS.name, bm25_sha256=keyword_hash, api_calls=0,
                   parameters=dict(chunker="fixed", chunk_size=500, overlap=100, chunks=len(chunks),
                                   documents=len(documents), dense_k=K, bm25_k=K, top_k=K,
                                   rrf_k=CONSTANTS, tie_break=TIE_BREAK, threshold=None),
                   groups=stats, union=compare(pairs)["union_up_to_six"], depth_10=cache_audit())
    details = []
    for i, case in enumerate(cases):
        results = {}
        for name, rows in groups.items():
            r = rows[i]
            results[name] = dict(ranking=r.get("full_ranking", r["candidates"]),
                                 evidence_indices=sorted(evidence(r)), hit=r["hit"], recall=r["recall"],
                                 reciprocal_rank=r["reciprocal_rank"], latency_ms=r["latency_ms"])
        details.append(dict(case, results=results, union_evidence_indices=sorted(evidence(dense[i]) | evidence(bm25[i]))))
    return summary, details


def main():
    summary, rows = run()
    folder = ROOT / datetime.now(timezone.utc).strftime("rrf_dev_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(exist_ok=False)
    with (folder / "results.jsonl").open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (folder / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, ensure_ascii=False, allow_nan=False)
    print(folder.name)


if __name__ == "__main__":
    main()
