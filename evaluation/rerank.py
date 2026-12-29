"""Offline real-model A/B evaluation on the saved 5+5 RRF pools. No model downloads."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from statistics import fmean
from time import perf_counter

import psutil

from app.services.reranker import MODEL, MODEL_DIR, REVISION, WEIGHTS, OnnxScorer, Reranker
from app.services.rrf import fuse
from .bm25 import BASELINE, ROOT
from .chunk_quality import build_chunks
from .dataset import load_dataset
from .metrics import percentile
from .query_vectors import CACHE, digest
from .retrieval_depth import score
from .rrf import changes, metrics

SOURCE = ROOT / "retrieval_depth_20261227T160914567387Z"
HASHES = {
    "config.json": "cc2cfe51aa3fd759d21d21acf5dfd6994aa67a3c9210636d22e143699d336c77",
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    WEIGHTS: "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pool_for(case, saved, chunks):
    if case["split"] != "dev" or any(saved[key] != val for key, val in case.items()):
        raise ValueError("Unexpected development case")
    depth = saved["depths"]["5"]

    def raw(items):
        return [dict(chunk_id=h["chunk_id"], rank=h["rank"], raw_score=h["score"]) for h in items[:5]]

    fused = fuse(raw(depth["dense"]), raw(saved["bm25"]), k=60, top_k=5)
    recorded = depth["fused"][:5]
    if len(fused) != 5 or [c["rank"] for c in recorded] != [1, 2, 3, 4, 5]:
        raise ValueError("Incomplete RRF pool")
    for h, old in zip(fused, recorded, strict=True):
        c = chunks[h["chunk_id"]]
        if (any(h[k] != old[k] for k in ("chunk_id", "rank", "rrf_score", "routes"))
                or (c["doc_id"], c["start_char"], c["end_char"]) != (old["doc_id"], old["start"], old["end"])):
            raise ValueError("RRF replay mismatch")
        h.update(document_id=c["doc_id"], text=c["text"])
    return fused


def inputs():
    documents, cases, dataset = load_dataset()
    cases = [c for c in cases if c["split"] == "dev"]
    summary = json.loads((SOURCE / "summary.json").read_bytes())
    expected = dict(chunker="fixed", chunk_size=500, overlap=100, top_k=3, rrf_k=60, distance_gate=None)
    if (summary["dataset_sha256"] != dataset or summary["split"] != "dev"
            or not expected.items() <= summary["parameters"].items()
            or sha(CACHE) != summary["cache"]["sha256"]
            or sha(BASELINE / "requests.jsonl") != summary["document_vectors_sha256"]):
        raise ValueError("Different corpus, settings or vector cache")
    chunks = {c["id"]: c for c in build_chunks(documents, "fixed", 500, 100)}
    if summary["ordered_chunks"] != [dict(id=k, text_sha256=digest(v["text"])) for k, v in chunks.items()]:
        raise ValueError("Chunk order or text changed")
    rows = [json.loads(line) for line in (SOURCE / "results.jsonl").read_bytes().splitlines()]
    if len(cases) != 70 or len(rows) != 70:
        raise ValueError("Expected 70 development cases")
    return chunks, [(q, pool_for(q, r, chunks)) for q, r in zip(cases, rows, strict=True)], summary


def evaluate():
    chunks, cases, source = inputs()
    if any(sha(MODEL_DIR / file) != expected for file, expected in HASHES.items()):
        raise ValueError("Unverified model files")
    process = psutil.Process()
    rss = lambda: process.memory_info().rss / 2**20
    initial = rss()
    engine = Reranker(loader=lambda: OnnxScorer(MODEL_DIR))
    start = perf_counter()
    model = engine.load()
    load_ms = (perf_counter() - start)*1000
    loaded = rss()
    # Warm up one complete query. Its score is excluded and never used in the comparison.
    model.predict(cases[0][0]["question"], [h["text"] for h in cases[0][1]])
    before, after, times, details = [], [], [], []
    truncated = 0
    for q, pool in cases:
        a = score(q, pool, chunks, 0)
        start = perf_counter()
        ranked = engine.rerank(q["question"], pool, top_k=5)
        ms = (perf_counter() - start)*1000
        if (len(ranked) != 5 or any(h["rerank_status"] != "ok" for h in ranked)
                or sorted(h["chunk_id"] for h in pool) != sorted(h["chunk_id"] for h in ranked)):
            raise RuntimeError("Model unavailable or changed candidate pool")
        times.append(ms)
        b = score(q, [dict(h, raw_score=h["rerank_score"]) for h in ranked], chunks, ms)
        before.append(a)
        after.append(b)
        for c, h in zip(b["ranking"], ranked, strict=True):
            c.update({k: v for k, v in h.items() if k.startswith("rerank_") or k == "pre_rerank_rank"})
            truncated += h["rerank_truncated"]
        details.append(dict(q, rrf=a["ranking"], reranked=b["ranking"], inference_ms=ms,
                            recall_before=a["recall"], recall_after=b["recall"],
                            rr_before=a["reciprocal_rank"], rr_after=b["reciprocal_rank"]))
    peak = getattr(process.memory_info(), "peak_wset", None)
    usage = dict(before_load_mib=initial, loaded_mib=loaded, final_mib=rss(),
                 process_peak_mib=peak/2**20 if peak else None)
    baseline = metrics(before)
    if not baseline.items() <= source["groups"]["rrf_5"].items():
        raise ValueError("Reference metrics differ")
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), split="dev", mode="real_local_onnx",
                  dataset_sha256=source["dataset_sha256"], source=SOURCE.name, source_sha256=sha(SOURCE/"results.jsonl"),
                  model=MODEL, revision=REVISION, hashes=HASHES, providers=model.session.get_providers(),
                  platform=platform.platform(), cpu=platform.processor(), memory=usage, load_ms=load_ms,
                  versions={p: version(p) for p in ("onnxruntime", "tokenizers", "numpy")},
                  parameters=dict(dense_k=5, bm25_k=5, rrf_k=60, pool=5, top_k=3,
                                  chunk_size=500, overlap=100, strategy="fixed", batch_size=engine.batch_size,
                                  max_tokens=model.limit, threads=model.session.get_session_options().intra_op_num_threads,
                                  truncation="longest_first/right", ties="original_rank"),
                  steady_query_ms=dict(mean=fmean(times), p50=percentile(times,.5), p95=percentile(times,.95)),
                  warmup_queries=1, pairs=350, truncated=truncated, api_calls=0, fallback_count=0,
                  rrf=baseline, reranked=metrics(after), changes=changes(before, after))
    return report, details


def main():
    report, details = evaluate()
    directory = ROOT / datetime.now(timezone.utc).strftime("rerank_dev_%Y%m%dT%H%M%S%fZ")
    directory.mkdir(exist_ok=False)
    with (directory / "results.jsonl").open("x", encoding="utf8") as out:
        for row in details:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (directory / "summary.json").open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(directory.name)


if __name__ == "__main__":
    main()
