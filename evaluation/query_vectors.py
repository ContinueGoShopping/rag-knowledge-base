"""Validate the archived inputs and maintain a bounded, dev-only query cache."""
import argparse
import hashlib
import json
import math
import os
import zipfile
from pathlib import Path

from filelock import FileLock

from .bm25 import BASELINE, ROOT, read_dense
from .chunk_quality import build_chunks
from .dataset import load_dataset

MODEL, DIM, BATCH, LIMIT = "embedding-3", 1024, 8, 9
CACHE = ROOT / "dev_query_vectors" / "batches.jsonl"


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def validate_vector(v):
    if len(v) != DIM or not all(type(x) in (int, float) and math.isfinite(x) for x in v) or not any(v):
        raise ValueError("Invalid embedding")


def archived_chunks(archive):
    """Reproduce the archived sorted paths and fixed window loop without executing ZIP code."""
    ordered = []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.startswith("evaluation/corpus/") and n.endswith(".txt")):
            text = z.read(name).decode("utf8").replace("\r\n", "\n").replace("\r", "\n").strip()
            start = 0
            while start < len(text):
                end = min(start + 500, len(text))
                ordered.append((Path(name).stem, start, end, text[start:end]))
                if end == len(text):
                    break
                start = end - 100
    return ordered


def frozen_inputs():
    docs, all_cases, version = load_dataset()
    cases = [q for q in all_cases if q["split"] == "dev"]
    chunks = build_chunks(docs, "fixed", 500, 100)
    if len(cases) != 70 or len(chunks) != 105 or len(docs) != 30:
        raise ValueError("Unexpected development dataset")
    actual = [(c["doc_id"], c["start_char"], c["end_char"], c["text"]) for c in chunks]
    if actual != archived_chunks(BASELINE / "inputs.zip"):
        raise ValueError("Archived document order, spans or text changed")
    dense, dense_hash = read_dense(BASELINE, version, cases, {c["id"]: c for c in chunks})
    log = [json.loads(line) for line in (BASELINE / "requests.jsonl").read_bytes().splitlines()]
    config = dict(dataset=version, split="dev", model=MODEL, dimensions=DIM, batch=BATCH,
                  space="l2", chunk_size=500, overlap=100)
    if not config.items() <= log[0].items():
        raise ValueError("Incompatible vector log")
    queries = [r["row"] for r in log if r.get("event") == "query"]
    if [(r["id"], r["question"]) for r in queries] != [(r["id"], r["question"]) for r in cases]:
        raise ValueError("Query order changed")
    vectors = []
    for batch in (r for r in log if r.get("event") == "index"):
        n = min(BATCH, len(chunks) - len(vectors))
        if n <= 0 or n != len(batch["vectors"]) or batch["usage"]["inputs"] != n:
            raise ValueError("Inconsistent document batch")
        for v in batch["vectors"]:
            validate_vector(v)
            vectors.append(v)
    if len(vectors) != len(chunks):
        raise ValueError("Missing document vectors")
    return version, cases, chunks, vectors, dense, dense_hash


def query_plan(path, cases, version):
    expected = {c["id"]: digest(c["question"].strip()) for c in cases}
    if not cases or len(expected) != len(cases) or any(q["split"] != "dev" for q in cases):
        raise ValueError("Only unique development questions allowed")
    config = dict(dataset_sha256=version, split="dev", model=MODEL, dimensions=DIM)
    cache, attempts, completed = {}, [], []
    if path.is_file():
        for line in path.read_bytes().splitlines():
            r = json.loads(line)
            if not config.items() <= r.items():
                raise ValueError("Query cache configuration changed")
            if r["event"] == "start":
                attempts.append(r["attempt"])
                continue
            if (r["event"] != "success" or r["attempt"] not in attempts
                    or r["attempt"] in completed or not 1 <= len(r["items"]) <= BATCH):
                raise ValueError("Invalid query cache log")
            completed.append(r["attempt"])
            for item in r["items"]:
                qid = item["id"]
                if qid in cache or qid not in expected or item["text_sha256"] != expected[qid]:
                    raise ValueError("Unexpected ID or changed query")
                validate_vector(item["vector"])
                cache[qid] = item["vector"]
    missing = [q for q in cases if q["id"] not in cache]
    planned = math.ceil(len(missing)/BATCH)
    if attempts != list(range(1, len(attempts)+1)) or len(attempts) + planned > LIMIT:
        raise ValueError("Insufficient remaining query request budget")
    return config, cache, missing, len(attempts), planned


def fill(path, cases, version, fetch):
    """Reserve each request on disk before sending. Incomplete attempts still count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=0):
        config, _, missing, attempts, _ = query_plan(path, cases, version)

        def append(**event):
            with path.open("a", encoding="utf8") as out:
                out.write(json.dumps(dict(config, **event), allow_nan=False) + "\n")
                out.flush()
                os.fsync(out.fileno())

        for start in range(0, len(missing), BATCH):
            batch = missing[start:start+BATCH]
            texts = [q["question"].strip() for q in batch]
            attempts += 1
            append(event="start", attempt=attempts, ids=[q["id"] for q in batch])
            vectors, usage = fetch(texts)
            items = []
            for q, text, vector in zip(batch, texts, vectors, strict=True):
                validate_vector(vector)
                items.append(dict(id=q["id"], text_sha256=digest(text), vector=vector))
            append(event="success", attempt=attempts, usage=usage, items=items)
            print(f"Cached batch {attempts}, inputs {len(items)}, tokens {usage['total_tokens']}", flush=True)


def live(cases, version):
    import logging
    from dotenv import dotenv_values
    from zai import ZhipuAiClient
    from app.services.embedding import embed_batch
    from .baseline import Meter

    logging.disable(logging.CRITICAL)
    key = os.getenv("ZHIPU_API_KEY") or dotenv_values(ROOT.parents[1] / ".env").get("ZHIPU_API_KEY")
    if not key:
        raise ValueError("Missing credentials")
    client = ZhipuAiClient(api_key=key, base_url="https://open.bigmodel.cn/api/paas/v4", max_retries=0)
    meter = Meter(client.embeddings.create)

    def fetch(texts):
        embeddings = embed_batch(meter, texts, model=MODEL, dimensions=DIM)
        return embeddings, meter.calls[-1]

    try:
        fill(CACHE, cases, version, fetch)
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fill-dev-cache", action="store_true")
    args = parser.parse_args()
    version, cases, chunks, vectors, _, _ = frozen_inputs()
    config, cache, missing, used, planned = query_plan(CACHE, cases, version)
    print(dict(config, matched_chunks=len(chunks), verified_vectors=len(vectors), cached=len(cache),
               missing=len(missing), spent=used, planned=planned, batch=BATCH, limit=LIMIT), flush=True)
    if args.fill_dev_cache and planned:
        try:
            live(cases, version)
        except Exception as exc:
            raise SystemExit(f"Stopped after {type(exc).__name__}, status={getattr(exc, 'status_code', None)}") from None


if __name__ == "__main__":
    main()
