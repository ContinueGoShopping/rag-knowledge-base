"""Frozen V2 holdout. The only network operation is explicit, budgeted --embed."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4

os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"

from filelock import FileLock
import numpy as np
import psutil

from app.services.bm25 import BM25Index, K1, B
from app.services.reranker import MODEL, MODEL_DIR, REVISION, Reranker, OnnxScorer
from app.services.rrf import fuse, TIE_BREAK
from .ablation_cache import ARMS, CONFIG, DATA, LOG, OUTPUT, VERSION, digest, inputs, plan
from .comparison import write_json
from .dataset import load_dataset
from .query_vectors import validate_vector
from .rerank import sha

PIN = "c3358bd5a0b2e8843abf9312b76ac0b2982180a621cc280bd68a6912ddc15a3e"
ROOT = OUTPUT / "holdout"
MANIFEST = ROOT / "manifest.json"
CACHE = ROOT / "test_vectors.jsonl"
RAW = ROOT / "observations.jsonl"
BATCHES = (8, 8, 8, 6)
SCHEMES = dict(A="A.dense", B="D.dense", C="D.bm25", D="D.rrf", E="D.reranked")
HEADER = dict(CONFIG, split="test", protocol_sha256=PIN)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def append(path, record):
    with path.open("a", encoding="utf8") as out:
        out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def preflight():
    protocol = DATA / "protocol.json"
    require(sha(protocol) == PIN, "Protocol changed")
    p = read(protocol)
    for section in ("artifacts_sha256", "implementation_sha256"):
        for file, checksum in p[section].items():
            # A frozen path can refer to the original Windows workspace.
            relative = next(file[file.index(prefix):] for prefix in
                            (".local_docs/", "evaluation/", "app/", "tests/", "requirements.txt")
                            if prefix in file)
            require(sha(DATA.parents[2] / relative) == checksum, f"Hash mismatch: {relative}")
    runtime = p["runtime"]
    require(platform.python_version() == runtime["python"] and
            all(version(k) == v for k, v in runtime["packages"].items()), "Runtime changed")
    params = p["fixed_parameters"]
    model = params["reranker"]
    require((MODEL, REVISION) == (model["model"], model["revision"]) and
            all(sha(MODEL_DIR / name) == val for name, val in model["hashes"].items()), "Model changed")
    require(params["bm25"] == dict(k1=K1, b=B) and list(TIE_BREAK) == params["rrf_ties"]
            and params["embedding"] == HEADER["model"] and params["dimensions"] == HEADER["dimensions"]
            and params["batch"] == 8 and params["space"] == "squared_l2"
            and [params[k] for k in ("dense_k", "bm25_k", "rrf_k", "top_k")] == [5, 5, 60, 3]
            and model["pool"] == 5, "Unexpected retrieval configuration")
    docs, all_cases, v = load_dataset(DATA)
    dev, arms, base, tasks = inputs()
    vectors, todo, cost = plan(LOG, tasks, base)
    dev_folder = OUTPUT / Path(p["run"]).name
    summary = read(dev_folder / "summary.json")
    require(v == VERSION == p["dataset_sha256"] == summary["dataset_sha256"]
            and len(docs) == 30 and not todo and cost == p["development"]["cost"] == summary["cost"],
            "Incomplete frozen cache")
    for arm, chunks in arms.items():
        control = p["development"]["controls"][arm]
        require(ARMS[arm] == tuple(control[k] for k in ("strategy", "chunk_size", "overlap"))
                and chunks == lines(dev_folder / f"chunks_{arm}.jsonl"), "Changed chunk order")
        for c in chunks:
            require(docs[c["doc_id"]][c["start_char"]:c["end_char"]] == c["text"], "Chunk offset")
            validate_vector(vectors[digest(c["text"])])
    test = [q for q in all_cases if q["split"] == "test"]
    require(len(test) == 30 and len(dev) == 70 and sum(q["answerable"] for q in test) == 24
            and not any(digest(q["question"].strip()) in vectors for q in test), "Unexpected split")
    return p, test, arms, vectors, dev[0]


def prepare(p, test, arms):
    ROOT.mkdir(parents=True, exist_ok=True)
    info = dict(HEADER, created_utc=datetime.now(timezone.utc).isoformat(), schemes=SCHEMES,
                frozen_arms=p["development"]["controls"], tests=p["final_test"],
                parameters=p["fixed_parameters"], gates=p["development"]["refusal_controls"],
                extra_controls=[], types=dict(Counter(q["type"] for q in test)),
                chunk_counts={a: len(c) for a, c in arms.items()},
                commands=["python -m evaluation.holdout " + arg for arg in
                          ("--prepare", "--embed", "--run", "--verify")],
                runner_sha256=sha(Path(__file__)), batches=BATCHES,
                timing="One dev warmup per stage. Unfiltered per-query wall times. Sum stages before percentiles.",
                coverage="Whole annotated spans in same source. Report top3, pool and union separately.",
                truncation="Compare normalized decoded source tokens before/after right truncation, no rescoring.",
                selection="All frozen arms once. No refit. Errors invalidate the run.")
    write_json(MANIFEST, info)


def batches(cases):
    require(len(cases) == 30 and len({q["id"] for q in cases}) == 30
            and all(q["split"] == "test" and q["question"].strip() for q in cases), "Expected test only")
    return [cases[i:i+8] for i in range(0, 30, 8)]


def query_cache(path, cases):
    groups = batches(cases)
    saved, calls = {}, []
    for event in lines(path) if path.exists() else []:
        require(HEADER.items() <= event.items(), "Changed vector profile")
        n = len(calls)
        if event["event"] == "reserved":
            require(n < 4 and n == len(saved) // 8 and event["attempt"] == n + 1, "Unresolved request")
            expected = {q["id"]: digest(q["question"].strip()) for q in groups[n]}
            require(event["texts"] == expected, "Question mismatch")
            calls.append(event)
        else:
            require(event["event"] == "success" and n and event["attempt"] == n
                    and "usage" not in calls[-1] and event["usage"]["inputs"] == BATCHES[n-1],
                    "Invalid cache event")
            for q, v in zip(groups[n-1], event["vectors"], strict=True):
                validate_vector(v)
                saved[q["id"]] = v
            calls[-1]["usage"] = event["usage"]
    require(all("usage" in c for c in calls), "Attempt already spent. No retry within four requests")
    return saved, calls


def fill(path, cases, fetch):
    groups = batches(cases)
    with FileLock(str(path) + ".lock", timeout=0):
        _, calls = query_cache(path, cases)
        for n, group in enumerate(groups[len(calls):], len(calls)+1):
            texts = [q["question"].strip() for q in group]
            require(n <= 4 and len(texts) == BATCHES[n-1], "Request budget")
            keys = {q["id"]: digest(q["question"].strip()) for q in group}
            append(path, dict(HEADER, event="reserved", attempt=n, texts=keys))
            vectors, usage = fetch(texts)
            for _, vector in zip(texts, vectors, strict=True):
                validate_vector(vector)
            append(path, dict(HEADER, event="success", attempt=n, usage=usage, vectors=vectors))
            print("Embedding batch", n, usage, flush=True)


def embed(cases):
    from dotenv import dotenv_values
    from zai import ZhipuAiClient
    from .baseline import Meter
    from app.services.embedding import embed_batch

    logging.disable(logging.CRITICAL)
    secret = os.getenv("ZHIPU_API_KEY") or dotenv_values(DATA.parents[2] / ".env").get("ZHIPU_API_KEY")
    require(secret, "Missing API key")
    client = ZhipuAiClient(api_key=secret, base_url="https://open.bigmodel.cn/api/paas/v4", max_retries=0)
    try:
        meter = Meter(client.embeddings.create)

        def fetch(texts):
            vectors = embed_batch(meter, texts, model=HEADER["model"], dimensions=HEADER["dimensions"])
            return vectors, meter.calls[-1]

        fill(CACHE, cases, fetch)
    finally:
        client.close()


def timed(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


def rss():
    return psutil.Process().memory_info().rss / 2**20


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def vector_search(collection, vector, limit):
    found = collection.query(query_embeddings=[vector], n_results=limit, include=["distances"])
    return [dict(chunk_id=cid, rank=i, raw_score=float(d))
            for i, (cid, d) in enumerate(zip(found["ids"][0], found["distances"][0], strict=True), 1)]


def keyword_search(index, question):
    return [dict(chunk_id=h["chunk_id"], rank=h["rank"], raw_score=h["raw_score"])
            for h in index.search(question, 5)]


def pool_for(left, right, lookup):
    hits = fuse(left, right, k=60, top_k=5)
    for h in hits:
        h["text"] = lookup[h["chunk_id"]]["text"]
    return hits


def run_arm(collection, chunks, arm, cases, queries, vectors, warm, engine):
    full = arm in ("A", "D")
    lookup = {c["id"]: c for c in chunks}
    ids = list(lookup)
    embeddings = [vectors[digest(c["text"])] for c in chunks]
    matrix = np.asarray(embeddings, dtype=np.float32)
    _, insert_ms = timed(collection.upsert, ids=ids, embeddings=embeddings,
                         documents=[c["text"] for c in chunks])
    require(collection.count() == len(ids), "Incomplete index")
    build = dict(upsert_ms=insert_ms, chunks=len(chunks))
    warm_q = warm["question"].strip()
    warm_v = vectors[digest(warm_q)]
    _, build["first_dense_ms"] = timed(vector_search, collection, warm_v, 3)
    if full:
        index, build["bm25_build_ms"] = timed(BM25Index, chunks)
        pool = pool_for(vector_search(collection, warm_v, 5), keyword_search(index, warm_q), lookup)
        first, build["warmup_pair_batch_ms"] = timed(engine.rerank, warm_q, pool, 5)
        require(all(h["rerank_status"] == "ok" for h in first), "Warmup fallback")
    build["rss_ready_mib"] = rss()
    for q in cases:
        question, v = q["question"].strip(), queries[q["id"]]
        timings = {}
        hits = {}
        hits["dense"], timings["dense"] = timed(vector_search, collection, v, 3)
        if full:
            hits["dense5"], timings["dense5"] = timed(vector_search, collection, v, 5)
            hits["bm25"], timings["bm25"] = timed(keyword_search, index, question)
            pool, timings["rrf"] = timed(pool_for, hits["dense5"], hits["bm25"], lookup)
            ranked, timings["rerank"] = timed(engine.rerank, question, pool, 5)
            require(len(ranked) == len(pool) == 5 and all(h["rerank_status"] == "ok" for h in ranked)
                    and {h["chunk_id"] for h in ranked} == {h["chunk_id"] for h in pool},
                    "Reranking failed or pool mismatch")
            for h in pool + ranked:
                h.pop("text")
            hits.update(rrf=pool, reranked=ranked)
        exact = np.sum((matrix - np.asarray(v, dtype=np.float32))**2, axis=1)
        ref = [ids[i] for i in np.argsort(exact, kind="stable")[:5]]
        drift = [key for key in ("dense", "dense5") if key in hits and
                 [h["chunk_id"] for h in hits[key]] != ref[:len(hits[key])]]
        append(RAW, dict(arm=arm, id=q["id"], split="test", text_sha256=digest(question),
                         hits=hits, ms=timings, exact_top5=ref, discrepancies=drift))
    return build


def run(p, cases, arms, vectors, warm):
    import chromadb
    queries, calls = query_cache(CACHE, cases)
    require(len(queries) == 30 and len(calls) == 4, "Missing cached test vectors")
    write_json(ROOT / "start.json", dict(started=datetime.now(timezone.utc).isoformat(),
               manifest_sha256=sha(MANIFEST), cache_sha256=sha(CACHE)))
    require(not RAW.exists(), "Refusing to append to an old run")
    params = p["fixed_parameters"]
    model = params["reranker"]
    resource = dict(cpu=cpu_name(), logical_cpus=psutil.cpu_count(), system=platform.platform(),
                    physical_mib=psutil.virtual_memory().total / 2**20, rss_pre_mib=rss(), builds={})
    engine = Reranker(batch_size=5, loader=lambda: OnnxScorer(MODEL_DIR))
    scorer, resource["model_load_ms"] = timed(engine.load)
    require(scorer.limit == model["max_tokens"] and scorer.session.get_providers() == [model["provider"]]
            and scorer.session.get_session_options().intra_op_num_threads == model["threads"], "ONNX configuration")
    resource["rss_loaded_mib"] = rss()
    db, resource["client_ms"] = timed(chromadb.EphemeralClient)
    with db:
        for arm in p["final_test"]["controls"]["dense_only"]:
            coll, create = timed(db.create_collection, "test_" + uuid4().hex, embedding_function=None,
                                 configuration={"hnsw": {"space": "l2"}})
            require(all(coll.configuration["hnsw"][k] == v for k, v in params["hnsw"].items()), "HNSW mismatch")
            build = run_arm(coll, arms[arm], arm, cases, queries, vectors, warm, engine)
            resource["builds"][arm] = dict(build, create_ms=create)
            db.delete_collection(coll.name)
            print("Completed frozen arm", arm, flush=True)
    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    resource.update(peak_mib=peak / 2**20 if peak else None, rss_end_mib=rss(),
                    finished=datetime.now(timezone.utc).isoformat(), observations_sha256=sha(RAW),
                    embedding=[c["usage"] for c in calls])
    write_json(ROOT / "resources.json", resource)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("prepare", "embed", "run", "verify"):
        mode.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    p, cases, arms, vectors, warm = preflight()
    if args.prepare:
        prepare(p, cases, arms)
        print("Prepared", len(cases), BATCHES, SCHEMES)
        return
    require(read(MANIFEST)["runner_sha256"] == sha(Path(__file__)), "Changed runner")
    if args.embed:
        try:
            embed(cases)
        except Exception as exc:
            raise SystemExit(f"Stopped: {type(exc).__name__}, status={getattr(exc, 'status_code', None)}") from None
    elif args.run:
        run(p, cases, arms, vectors, warm)
    else:
        from .holdout_metrics import verify
        verify(p, cases, arms)


if __name__ == "__main__":
    main()
