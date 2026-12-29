"""Audit immutable holdout observations. No network, model scoring or threshold search."""
from itertools import combinations
import json
import re
import unicodedata

from app.services.rrf import fuse
from .comparison import write_json, write_rows
from .holdout import (ROOT, CACHE, MANIFEST, RAW, MODEL_DIR, SCHEMES, digest, lines, query_cache,
                      read, require, sha)
from .metrics import percentile
from .rejection import decision, summarize
from .retrieval_depth import score, coverage
from .rrf import changes, metrics


def quantiles(values):
    return {"n": len(values), "p50": percentile(values, .50), "p95": percentile(values, .95)}


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def visibility(tokenizer, truncation, q, chunk, hit):
    """Check evidence in the actual decoded source prefix, not the question."""
    if not hit["rerank_truncated"]:
        return {str(i): "visible" for i in hit["evidence_indices"]}
    pair = (q["question"].strip(), chunk["text"])

    def document(limit, length):
        ids = tokenizer.encode(pair, padding=None, truncation=limit).ids
        require(len(ids) == length and ids.count(2) == 3, "Unexpected XLM-R pair")
        sep = ids.index(2)
        require(ids[sep+1] == 2 and ids[-1] == 2, "Unexpected pair delimiter")
        return normalize(tokenizer.decode(ids[sep+2:-1]))

    original = document(None, hit["rerank_original_tokens"])
    visible = document(truncation, hit["rerank_tokens"])
    result = {}
    for i in hit["evidence_indices"]:
        quote = normalize(q["evidence"][i]["quote"])
        result[str(i)] = ("unknown" if original.count(quote) != 1
                          else "visible" if quote in visible else "cut")
    return result


def top_rank(row):
    return next((c["rank"] for c in row["candidates"] if c["evidence_indices"]), None)


def contrast(left, right):
    result = changes(left, right)
    result.update(improved=[], declined=[], same=[])
    for a, b in zip(left, right, strict=True):
        if a["answerable"]:
            before, after = top_rank(a), top_rank(b)
            key = "same" if before == after else "improved" if (before or 4) > (after or 4) else "declined"
            result[key].append([a["id"], before, after])
    return result


def validate_pool(hits):
    expected = fuse(hits["dense5"], hits["bm25"], k=60, top_k=5)
    require(expected == hits["rrf"], "RRF mismatch")
    reranked = hits["reranked"]
    require(len(reranked) == len(expected) == 5 and
            len({h["chunk_id"] for h in reranked}) == 5, "Duplicate or missing item")
    for i, hit in enumerate(reranked, 1):
        old = expected[hit["pre_rerank_rank"] - 1]
        require(hit["rank"] == i and old["chunk_id"] == hit["chunk_id"]
                and hit["rerank_status"] == "ok" and hit["routes"] == old["routes"], "Pool mismatch")
    require(sorted(reranked, key=lambda h: (-h["rerank_score"], h["pre_rerank_rank"])) == reranked,
            "Rerank ordering")


def analyze(p, cases, arms):
    from tokenizers import Tokenizer, Truncation

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json")).compile()
    truncation = Truncation(512, strategy="longest_first", direction="right")
    raw, resources = lines(RAW), read(ROOT / "resources.json")
    start = read(ROOT / "start.json")
    require(sha(RAW) == resources["observations_sha256"] and start["manifest_sha256"] == sha(MANIFEST)
            and sha(CACHE) == start["cache_sha256"], "Tampered input")
    vectors, calls = query_cache(CACHE, cases)
    require(len(vectors) == 30 and [c["usage"] for c in calls] == resources["embedding"], "Usage mismatch")
    expected = [(a, q["id"]) for a in p["final_test"]["controls"]["dense_only"] for q in cases]
    require(expected == [(r["arm"], r["id"]) for r in raw], "Missing, repeated or shuffled cases")
    data = {q["id"]: q for q in cases}
    groups, gates, timing, cuts, records = {}, {}, {}, {}, []
    chunks = {a: {c["id"]: c for c in v} for a, v in arms.items()}
    for obs in raw:
        arm, hits, times = obs["arm"], obs["hits"], obs["ms"]
        q = data[obs["id"]]
        require(obs["split"] == q["split"] == "test" and obs["text_sha256"] == digest(q["question"].strip()),
                "Query mismatch")
        full = arm in p["final_test"]["controls"]["full_comparison"]
        if full:
            validate_pool(hits)
            times["hybrid_cached"] = times["dense5"] + times["bm25"] + times["rrf"]
            times["reranked_cached"] = times["hybrid_cached"] + times["rerank"]
        for stage, duration in times.items():
            timing.setdefault(arm + "." + stage, []).append(duration)
        pools = {}
        for name, items in hits.items():
            limit = 3 if name == "dense" else 5
            require(len(items) == limit or (name == "bm25" and len(items) <= limit), "Invalid retrieval depth")
            entries = ([dict(h, raw_score=h["rerank_score"]) for h in items] if name == "reranked" else items)
            scored = score(q, entries, chunks[arm], times.get(name, times.get("rerank", 0)))
            groups.setdefault(arm + "." + name, []).append(scored)
            pools[name] = scored["ranking"]
            for rank, (c, hit) in enumerate(zip(pools[name], items, strict=True), 1):
                require(hit["rank"] == rank, "Rank error")
                c["distance" if name.startswith("dense") else "raw_score"] = c["score"]
                if name == "reranked":
                    c.update({k: v for k, v in hit.items() if k.startswith("rerank_") or k == "pre_rerank_rank"})
                    c["quote_visibility"] = visibility(tokenizer, truncation, q, chunks[arm][c["chunk_id"]], c)
        population = "answerable" if q["answerable"] else {"不足": "insufficient", "无关": "unrelated"}[q["type"]]
        decisions = {}
        if full:
            group = dict(q, candidates=pools, group=population)
            for name, policy in p["development"]["refusal_controls"][arm].items():
                d = decision(group, **policy)
                decisions[name] = d
                gates.setdefault(arm + "." + name, []).append(d)
            cuts.setdefault(arm, []).extend([(q["id"], h) for h in pools["reranked"]])
        records.append(dict(q, arm=arm, candidates=pools, rejection_group=population, decisions=decisions))
    truncation_stats = {}
    for arm, pairs in cuts.items():
        trimmed = [(qid, c) for qid, c in pairs if c["rerank_truncated"]]
        truncation_stats[arm] = dict(
            pairs=len(pairs), truncated=len(trimmed), affected_questions=len(set(qid for qid, _ in trimmed)),
            truncated_top3=sum(c["rank"] <= 3 for _, c in trimmed),
            evidence_pairs=sum(bool(c["evidence_indices"]) for _, c in pairs),
            truncated_evidence_pairs=sum(bool(c["evidence_indices"]) for _, c in trimmed),
            visibility_issues=[dict(id=qid, chunk=c["chunk_id"], rank=c["rank"], status=c["quote_visibility"])
                               for qid, c in trimmed if set(c["quote_visibility"].values()) - {"visible"}])
    groups_summary = {}
    for key, rows in groups.items():
        by_type = {t: metrics([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})}
        groups_summary[key] = dict(metrics(rows), by_type=by_type, pool=coverage(rows))
    union = {}
    for arm in cuts:
        found = [set(i for key in ("dense5", "bm25") for c in row["candidates"][key]
                     for i in c["evidence_indices"]) for row in records if row["arm"] == arm]
        union[arm] = dict(covered=sum(map(len, found)), total=sum(len(q["evidence"]) for q in cases))
    comparisons = {a + "_to_" + b: contrast(groups[SCHEMES[a]], groups[SCHEMES[b]])
                   for a, b in combinations(SCHEMES, 2)}
    timing["online_batches"] = [v["elapsed_ms"] for v in resources["embedding"]]
    report = dict(split="test", version=p["dataset_sha256"], schemes=SCHEMES, groups=groups_summary,
                  changes=comparisons, rejection={k: summarize(v) for k, v in gates.items()},
                  timings_ms={k: quantiles(v) for k, v in timing.items()}, truncation=truncation_stats,
                  union=union, discrepancies=[(r["arm"], r["id"], r["discrepancies"]) for r in raw
                                              if r["discrepancies"]], resources=resources)
    return report, records


def verify(p, cases, arms):
    summary, records = analyze(p, cases, arms)
    for name, value in [("summary.json", summary), ("scored.jsonl", records)]:
        path = ROOT / name
        if path.exists():
            saved = read(path) if name.endswith(".json") else lines(path)
            require(saved == json.loads(json.dumps(value)), "Recalculation differs: " + name)
        elif name.endswith(".json"):
            write_json(path, value)
        else:
            write_rows(path, value)
    print("Verified", len(records), "case-arm observations from a single holdout run.")
