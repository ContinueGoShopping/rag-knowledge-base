"""Dense baseline using an ephemeral collection and the application's embedding checks."""
import random
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import chromadb

from app.services.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE
from app.services.embedding import (
    DEFAULT_BATCH_SIZE, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL,
    embed_batch, get_embedding_client, split_batches,
)
from .metrics import Candidate, evaluate, summarize
from .experiment import LIMIT
from .chunk_quality import analyze_chunks, build_chunks

CHUNK_SIZE, OVERLAP = DEFAULT_SIZE, DEFAULT_OVERLAP


def mock_embeddings(**kwargs):
    """Deterministic synthetic vectors, with no semantic meaning."""
    data = []
    for index, text in enumerate(kwargs["input"]):
        rng = random.Random(text)
        vector = [rng.uniform(-.05, .05) for _ in range(kwargs["dimensions"])]
        data.append(SimpleNamespace(index=index, embedding=vector))
    return SimpleNamespace(data=data, usage=None)


def usage_summary(calls, live):
    totals = {}
    for key in ("prompt_tokens", "total_tokens"):
        values = [entry[key] for entry in calls]
        totals[key] = sum(values) if values and None not in values else None
    return {"api_calls": len(calls) if live else 0,
            "mock_calls": 0 if live else len(calls), **totals}


class Meter:
    """Count logical SDK requests and record usage without intercepting network traffic."""
    def __init__(self, create):
        self.request = create
        self.embeddings = SimpleNamespace(create=self.create)
        self.calls = []

    def create(self, **kwargs):
        start = perf_counter()
        response = self.request(**kwargs)
        usage = getattr(response, "usage", None)
        self.calls.append({
            "elapsed_ms": (perf_counter() - start) * 1000,
            "inputs": len(kwargs["input"]),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        })
        return response


def run_baseline(documents, cases, *, k, threshold, live=False, log=None,
                 strategy="fixed", chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = build_chunks(documents, strategy, chunk_size, overlap)
    quality = analyze_chunks(chunks, cases)
    cut = {e["question_id"] for e in quality["split_evidence"]}
    batches = split_batches([c["text"] for c in chunks], DEFAULT_BATCH_SIZE)
    planned = len(batches) + len(cases)
    if live and (planned > LIMIT or any(q["split"] != "dev" for q in cases)):
        raise ValueError("Live evaluation restricted to dev within budget")
    if log:
        log.preflight(planned)
    db = chromadb.EphemeralClient()
    collection = db.create_collection(name="eval_" + uuid4().hex, embedding_function=None,
                                      configuration={"hnsw": {"space": "l2"}})
    try:
        client = Meter(get_embedding_client().embeddings.create if live else mock_embeddings)
        vectors = []
        for i, batch in enumerate(batches):
            if log and i < len(log.batches):
                client.calls.append(log.batches[i]["usage"])
                vectors.extend(log.batches[i]["vectors"])
                continue
            if log:
                log.start()
            batch_vectors = embed_batch(client, batch)
            if log:
                log.save("index", client.calls[-1], vectors=batch_vectors)
            vectors.extend(batch_vectors)
        index_calls = len(client.calls)
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[dict(source=c["doc_id"], start_char=c["start_char"],
                            end_char=c["end_char"], chunk_index=c["chunk_index"],
                            chunk_strategy=strategy, chunk_size=chunk_size, overlap=overlap)
                       for c in chunks],
            embeddings=vectors,
        )

        def search(question, limit):
            count = collection.count()
            if not count:
                return []
            vector = embed_batch(client, [question.strip()])[0]
            result = collection.query(query_embeddings=[vector], n_results=min(limit, count),
                                      include=["documents", "metadatas", "distances"])
            return [
                Candidate(m["source"], m["start_char"], m["end_char"], float(d), cid)
                for cid, m, d in zip(result["ids"][0], result["metadatas"][0],
                                     result["distances"][0], strict=True)
            ]

        rows = []
        for i, case in enumerate(cases):
            if log and i < len(log.queries):
                saved = log.queries[i]
                if saved["row"]["id"] != case["id"]:
                    raise ValueError("Unexpected question order")
                client.calls.append(saved["usage"])
                rows.append(saved["row"])
                continue
            if log:
                log.start()
            result, _ = evaluate([case], search, k, lambda item: item.score <= threshold)
            if case["id"] in cut:
                result[0]["failures"].append("split_evidence")
            rows.extend(result)
            if log:
                log.save("query", client.calls[-1], row=result[0])
        metrics = summarize(rows)
        queries = client.calls[index_calls:]
        for row, call in zip(rows, queries, strict=True):
            row["embedding_usage"] = usage_summary([call], live)
            for candidate in row["candidates"]:
                text = documents[candidate["doc_id"]]
                candidate["text"] = text[candidate["start"]:candidate["end"]]
        by_split = {split: summarize([row for row in rows if row["split"] == split])
                    for split in sorted({row["split"] for row in rows})}
        params = {
            "strategy": "dense", "k": k, "max_distance": threshold, "distance": "squared_l2",
            "chunker": strategy, "chunk_size": chunk_size, "overlap": overlap,
            "documents": len(documents), "chunks": len(chunks),
            "embedding_model": EMBEDDING_MODEL if live else "mock_random",
            "dimensions": EMBEDDING_DIMENSIONS, "batch_size": DEFAULT_BATCH_SIZE,
            "chromadb": chromadb.__version__, "hnsw": collection.configuration["hnsw"],
        }
        usage = {"index": usage_summary(client.calls[:index_calls], live),
                 "queries": usage_summary(queries, live),
                 "total": usage_summary(client.calls, live), "chat_calls": 0,
                 "batches": client.calls}
        if log:
            usage["logical_attempts"] = log.attempts
        return rows, {"parameters": params, "metrics": metrics, "by_split": by_split,
                      "usage": usage, "chunk_quality": quality}
    finally:
        db.delete_collection(collection.name)
        db.close()
