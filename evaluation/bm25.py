"""Offline development comparison. Only reads saved dense rankings, never runs a model."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter

import jieba

from app.services.bm25 import B, K1, BM25Index
from .chunk_quality import build_chunks
from .dataset import load_dataset
from .metrics import Candidate, evaluate, score_case, summarize

ROOT = Path(__file__).resolve().parents[1] / ".local_docs" / "evaluation"
BASELINE = ROOT / "live_enterprise_dev"
K = 3


def read_dense(folder, version, cases, chunks):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    expected = dict(strategy="dense", k=K, chunker="fixed", chunk_size=500, overlap=100,
                    chunks=len(chunks), embedding_model="embedding-3", dimensions=1024, distance="squared_l2")
    if (summary["dataset_sha256"] != version or summary["mode"] != "live" or summary["split"] != "dev"
            or not expected.items() <= summary["parameters"].items()):
        raise ValueError("Incompatible frozen baseline")
    data = (folder / "results.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != {q["id"] for q in cases}:
        raise ValueError("Development IDs differ")
    dense = []
    for q in cases:
        row = by_id[q["id"]]
        if row["mode"] != "live" or any(row[key] != value for key, value in q.items()):
            raise ValueError("Changed development case")
        candidates = []
        for rank, c in enumerate(row["candidates"], 1):
            chunk = chunks[c["chunk_id"]]
            if (rank != c["rank"] or rank > K or c["text"] != chunk["text"]
                    or (c["doc_id"], c["start"], c["end"]) !=
                       (chunk["doc_id"], chunk["start_char"], chunk["end_char"])):
                raise ValueError("Changed vector candidate")
            candidates.append(Candidate(c["doc_id"], c["start"], c["end"], c["score"], c["chunk_id"]))
        rescored = score_case(q, candidates, K, lambda _: True)
        dense.append(dict(rescored, latency_ms=row["latency_ms"]))
    if summarize(dense)["before_filter"] != summary["metrics"]["before_filter"]:
        raise ValueError("Frozen metrics differ")
    return dense, hashlib.sha256(data).hexdigest()


def evidence(row):
    return {i for c in row["candidates"] for i in c["evidence_indices"]}


def ranking(rows):
    positive = [r for r in rows if r["answerable"]]
    metrics = summarize(rows)["before_filter"]
    top = [int(r["reciprocal_rank"] == 1) for r in positive]
    return dict(metrics, hit_at_1=fmean(top) if top else None,
                hits=sum(r["hit"] for r in positive), empty=sum(not r["candidates"] for r in rows))


def compare(pairs):
    positive = [(d, b) for d, b in pairs if d["answerable"]]
    covered = [len(evidence(d) | evidence(b)) for d, b in positive]
    totals = [len(d["evidence"]) for d, _ in positive]
    union = dict(macro_recall=fmean(c/n for c, n in zip(covered, totals)) if totals else None,
                 hit=fmean(bool(c) for c in covered) if totals else None,
                 covered=sum(covered), total=sum(totals),
                 fully_covered=sum(c == n for c, n in zip(covered, totals)))
    return dict(questions=len(pairs), answerable=len(positive),
                vector=ranking([d for d, _ in pairs]), bm25=ranking([b for _, b in pairs]),
                vector_only=[d["id"] for d, b in positive if d["hit"] and not b["hit"]],
                bm25_only=[d["id"] for d, b in positive if b["hit"] and not d["hit"]],
                both_miss=[d["id"] for d, b in positive if not d["hit"] and not b["hit"]],
                union_up_to_six=union)


def run():
    documents, cases, version = load_dataset()
    cases = [q for q in cases if q["split"] == "dev"]
    if len(cases) != 70:
        raise ValueError("Expected the frozen 70 development questions")
    chunks = {c["id"]: c for c in build_chunks(documents, "fixed", 500, 100)}
    dense, digest = read_dense(BASELINE, version, cases, chunks)
    start = perf_counter()
    jieba.initialize()
    ready = perf_counter()
    index = BM25Index(dict(c, document_id=c["doc_id"], source=c["doc_id"]) for c in chunks.values())
    built = perf_counter()

    def query(text, k):
        return [Candidate(c["document_id"], c["start_char"], c["end_char"], c["raw_score"], c["chunk_id"])
                for c in index.search(text, k)]

    rows, metrics = evaluate(cases, query, K, lambda _: True)
    pairs = list(zip(dense, rows, strict=True))
    for d, b in pairs:
        for c in b["candidates"]:
            c["text"] = chunks[c["chunk_id"]]["text"]
        b.update(vector_candidates=d["candidates"], union_evidence_indices=sorted(evidence(d) | evidence(b)))
    summary = dict(
        created_utc=datetime.now(timezone.utc).isoformat(), split="dev", mode="offline",
        dataset_sha256=version, vector_results_sha256=digest, vector_source=BASELINE.name,
        parameters=dict(chunker="fixed", chunk_size=500, overlap=100, documents=len(documents),
                        chunks=len(chunks), k=K, jieba=jieba.__version__, tokenizer="NFKC search HMM=False",
                        k1=K1, b=B, idf="ln(1+(N-df+0.5)/(df+0.5))", unique_query_terms=True,
                        tokenizer_source_sha256=hashlib.sha256(
                            (Path(__file__).resolve().parents[1] / "app/services/bm25.py").read_bytes()).hexdigest()),
        api_calls=0, comparison=compare(pairs),
        by_type={t: compare([(d, b) for d, b in pairs if d["type"] == t])
                 for t in sorted({q["type"] for q in cases})},
        timing_ms=dict(jieba_init=(ready-start)*1000, bm25_build=(built-ready)*1000,
                       bm25_with_init=(built-start)*1000, bm25_query=metrics["latency_ms"],
                       saved_vector_including_online_embedding=summarize(dense)["latency_ms"]))
    return rows, summary


def main():
    rows, summary = run()
    folder = ROOT / datetime.now(timezone.utc).strftime("bm25_dev_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(exist_ok=False)
    with (folder / "results.jsonl").open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (folder / "summary.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2, ensure_ascii=False, allow_nan=False)
    print(folder.name)
    print(json.dumps(summary["comparison"], ensure_ascii=False))
    print(json.dumps(summary["timing_ms"]))


if __name__ == "__main__":
    main()
