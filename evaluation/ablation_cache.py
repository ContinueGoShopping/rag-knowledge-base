"""Content-keyed, dev-only delta cache for the reviewed dataset and chunk ablation."""
import argparse
import json
import logging
import os

from filelock import FileLock

from .chunk_quality import build_chunks
from .dataset import ROOT, check_coverage, load_dataset
from .query_vectors import (BATCH, CACHE, DIM, MODEL, digest, frozen_inputs, query_plan, validate_vector)

DATA = ROOT / "datasets" / "v2"
OUTPUT = ROOT.parent / ".local_docs" / "evaluation" / "v2"
LOG = OUTPUT / "embeddings.jsonl"
LIMIT = 65
VERSION = "51c875f7b0c1f64b53a9903e17669e57e4a9c553e0057c0518eb9fb3e6d06ae9"
CONFIG = dict(dataset_sha256=VERSION, split="dev", model=MODEL, dimensions=DIM, batch=BATCH)
ARMS = dict(A=("fixed", 500, 100), B=("recursive", 500, 100),
            C=("fixed", 300, 60), D=("fixed", 800, 160))


def inputs():
    docs, all_cases, version = load_dataset(DATA)
    if version != VERSION or any(q["human_reviewed"] or not q["ai_reviewed"]
                                 or not q["rule_validated"] for q in all_cases):
        raise ValueError("Unexpected reviewed dataset")
    cases = [q for q in all_cases if q["split"] == "dev"]
    prior, questions, original, vectors, _, _ = frozen_inputs()
    _, old, missing, _, _ = query_plan(CACHE, questions, prior)
    arms = {k: build_chunks(docs, *opts) for k, opts in ARMS.items()}
    check_coverage(cases, arms["A"])
    if original != arms["A"] or missing or len(cases) != 70:
        raise ValueError("V1 input mismatch")
    cache = {digest(c["text"]): v for c, v in zip(original, vectors, strict=True)}
    tasks = {"queries": {}}
    for q, prev in zip(cases, questions, strict=True):
        if q["id"] != prev["id"] or prev["split"] != "dev":
            raise ValueError("Development split changed")
        text = q["question"].strip()
        if text == prev["question"].strip():
            cache[digest(text)] = old[q["id"]]
        else:
            tasks["queries"][digest(text)] = text
    for key, chunks in arms.items():
        tasks[key] = {digest(c["text"]): c["text"] for c in chunks}
    return cases, arms, cache, tasks


def batches(tasks, cached):
    """Assign each unseen exact text to its first arm, preserving source order."""
    seen = set(cached)
    for arm, items in tasks.items():
        missing = [k for k in items if k not in seen]
        seen.update(missing)
        for start in range(0, len(missing), BATCH):
            yield arm, missing[start:start+BATCH]


def plan(path, tasks, base):
    cache = dict(base)
    attempts, usage = [], {}
    if path.exists():
        for line in path.read_bytes().splitlines():
            entry = json.loads(line)
            if not CONFIG.items() <= entry.items():
                raise ValueError("Incompatible embedding cache")
            n, arm, keys = entry["attempt"], entry["arm"], entry["keys"]
            if entry["event"] == "reserved":
                if n != len(attempts)+1 or (arm, keys) != next(batches(tasks, cache), None):
                    raise ValueError("Unexpected request")
                attempts.append((arm, keys))
            elif (entry["event"] == "saved" and n == len(attempts) and n > 0
                  and n not in usage and (arm, keys) == attempts[-1]):
                for key, vector in zip(keys, entry["vectors"], strict=True):
                    validate_vector(vector)
                    cache[key] = vector
                usage[n] = entry["usage"]
            else:
                raise ValueError("Invalid embedding log")
    todo = list(batches(tasks, cache))
    if len(attempts) + len(todo) > LIMIT:
        raise ValueError("Embedding request budget exceeded")
    cost = {}
    for name in tasks:
        numbers = [n for n, (arm, _) in enumerate(attempts, 1) if arm == name]
        tokens = [usage.get(n, {}).get("total_tokens") for n in numbers]
        missing = [keys for arm, keys in todo if arm == name]
        cost[name] = dict(requests=len(numbers), successful=sum(n in usage for n in numbers),
                          inputs=sum(len(attempts[n-1][1]) for n in numbers if n in usage),
                          total_tokens=sum(tokens) if None not in tokens else None,
                          pending=sum(map(len, missing)), planned=len(missing))
    return cache, todo, dict(limit=LIMIT, spent=len(attempts), planned=len(todo), groups=cost)


def populate(path, tasks, base, fetch):
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=0):
        _, todo, budget = plan(path, tasks, base)
        print(budget, flush=True)
        with path.open("a", encoding="utf8") as stream:
            def write(**entry):
                stream.write(json.dumps(dict(CONFIG, **entry), allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

            for n, (arm, keys) in enumerate(todo, budget["spent"]+1):
                texts = [tasks[arm][k] for k in keys]
                if not 1 <= len(keys) <= BATCH or n > LIMIT or list(map(digest, texts)) != keys:
                    raise ValueError("Invalid request plan")
                write(event="reserved", attempt=n, arm=arm, keys=keys)
                vectors, usage = fetch(texts)
                for _, v in zip(keys, vectors, strict=True):
                    validate_vector(v)
                write(event="saved", attempt=n, arm=arm, keys=keys, vectors=vectors, usage=usage)
                print(n, arm, len(keys), usage["total_tokens"], flush=True)


def live(tasks, base):
    from dotenv import dotenv_values
    from zai import ZhipuAiClient
    from app.services.embedding import embed_batch
    from .baseline import Meter

    logging.disable(logging.CRITICAL)
    key = os.getenv("ZHIPU_API_KEY") or dotenv_values(ROOT.parent / ".env").get("ZHIPU_API_KEY")
    if not key:
        raise ValueError("Missing credentials")
    client = ZhipuAiClient(api_key=key, base_url="https://open.bigmodel.cn/api/paas/v4", max_retries=0)
    try:
        meter = Meter(client.embeddings.create)

        def fetch(texts):
            return embed_batch(meter, texts, model=MODEL, dimensions=DIM), meter.calls[-1]

        populate(LOG, tasks, base, fetch)
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fill-dev-cache", action="store_true")
    args = parser.parse_args()
    cases, arms, base, tasks = inputs()
    _, todo, budget = plan(LOG, tasks, base)
    print(CONFIG, budget, flush=True)
    if args.fill_dev_cache and todo:
        try:
            live(tasks, base)
        except Exception as exc:
            raise SystemExit(f"Stopped: {type(exc).__name__}, status={getattr(exc, 'status_code', None)}") from None
