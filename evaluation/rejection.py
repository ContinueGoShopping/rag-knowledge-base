"""CPU-only development replay. No corpus loader, retrieval client or model is required."""
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app.services.rejection import decide
from .metrics import percentile

ROOT = Path(__file__).resolve().parents[1] / ".local_docs" / "evaluation"
DENSE = "live_enterprise_dev"
DEPTH = "retrieval_depth_20261227T160914567387Z"
RERANK = "rerank_dev_20261227T162722705781Z"
GROUPS = ("answerable", "insufficient", "unrelated")
GRIDS = {"dense_distance": [i / 100 for i in range(101)],
         "rerank_logit": [i / 4 for i in range(-40, 41)]}
ROUTES = {"dense_distance": "dense", "rerank_logit": "reranked", "bm25_score": "bm25"}


def validate_reranked(pool, ranked):
    # Distribution plots read score, whereas the serving gate reads rerank_score.
    # A failed or inconsistent run must not contribute a "correct refusal".
    originals = {h["chunk_id"]: h for h in pool}
    if (len(originals) != len(pool) or len(ranked) != len(pool)
            or {h["chunk_id"] for h in ranked} != originals.keys()):
        raise ValueError("Changed reranking pool")
    for h in ranked:
        before = originals[h["chunk_id"]]
        score = h.get("rerank_score")
        if (h.get("rerank_status") != "ok" or type(score) not in (int, float)
                or not math.isfinite(score) or score != h["score"]
                or before["rank"] != h["pre_rerank_rank"]
                or any(before[k] != h[k] for k in ("doc_id", "start", "end"))):
            raise ValueError("Inconsistent reranking record")


def load_inputs():
    streams, summaries, hashes = [], {}, {}
    for folder in (DENSE, DEPTH, RERANK):
        summary = json.loads((ROOT / folder / "summary.json").read_bytes())
        summaries[folder] = summary
        data = (ROOT / folder / "results.jsonl").read_bytes()
        hashes[folder] = hashlib.sha256(data).hexdigest()
        rows = [json.loads(line) for line in data.splitlines()]
        if (len(rows) != 70 or len({r["id"] for r in rows}) != 70 or summary["split"] != "dev"
                or any(r["split"] != "dev" for r in rows)):
            raise ValueError("Only 70 unique development records are supported")
        streams.append(rows)
    dense, depth, rerank = (summaries[k] for k in (DENSE, DEPTH, RERANK))
    settings = dict(dense_k=5, bm25_k=5, rrf_k=60, pool=5, top_k=3, chunk_size=500, overlap=100)
    if (len({s["dataset_sha256"] for s in summaries.values()}) != 1
            or dense["mode"] != "live" or dense["parameters"]["distance"] != "squared_l2"
            or depth["dense_sha256"] != hashes[DENSE] or rerank["source_sha256"] != hashes[DEPTH]
            or rerank["mode"] != "real_local_onnx" or rerank["fallback_count"]
            or not settings.items() <= rerank["parameters"].items()):
        raise ValueError("Incompatible saved runs")
    result = []
    for a, b, c in zip(*streams, strict=True):
        case = {k: a[k] for k in ("id", "split", "question", "type", "answerable", "evidence", "reference")}
        if (any(r[k] != v for k, v in case.items() for r in (b, c)) or a["mode"] != "live"
                or c["rrf"] != b["depths"]["5"]["fused"][:5] or len(c["rrf"]) != 5):
            raise ValueError("Question, labels or candidate pool mismatch")
        validate_reranked(c["rrf"], c["reranked"])
        group = "answerable" if case["answerable"] else {"不足": "insufficient", "无关": "unrelated"}[case["type"]]
        pools = dict(dense=a["candidates"], bm25=b["bm25"][:5], rrf=c["rrf"], reranked=c["reranked"])
        signals = {}
        for route, hits in pools.items():
            for rank, h in enumerate(hits, 1):
                labels = [i for i, e in enumerate(case["evidence"]) if h["doc_id"] == e["doc_id"]
                          and h["start"] <= e["start"] and h["end"] >= e["end"]]
                if h["rank"] != rank or h["evidence_indices"] != labels:
                    raise ValueError("Evidence alignment changed")
                h.pop("text", None)
                h.pop("kept", None)  # replay the raw pre-filter ranks
                h["distance" if route == "dense" else "raw_score"] = h["score"]
            scores = [h["score"] for h in hits]
            if scores != sorted(scores, reverse=route != "dense"):
                raise ValueError("Incorrect score order")
            signals[route] = scores[0] if scores else None
            signals[route + "_gap"] = abs(scores[1]-scores[0]) if len(scores) >= 2 else None
        result.append(dict(case, group=group, candidates=pools, signals=signals))
    if Counter(r["group"] for r in result) != dict(answerable=57, insufficient=9, unrelated=4):
        raise ValueError("Unexpected class counts")
    return result, dict(hashes=hashes, dataset_sha256=dense["dataset_sha256"], model=rerank["model"],
                        revision=rerank["revision"], parameters=settings)


def describe(rows):
    out = {}
    for signal in rows[0]["signals"]:
        values = {g: [r["signals"][signal] for r in rows
                      if r["group"] == g and r["signals"][signal] is not None] for g in GROUPS}
        ref = values["answerable"]
        out[signal] = {g: dict(n=len(v), min=min(v), p25=percentile(v,.25), median=percentile(v,.5),
                               p75=percentile(v,.75), max=max(v),
                               within_answerable_range=sum(min(ref) <= x <= max(ref) for x in v))
                       for g, v in values.items()}
    return out


def decision(case, route, policy, threshold):
    retained, diagnostic = decide(case["candidates"][route][:3], policy, threshold)
    covered = {i for h in retained for i in h["evidence_indices"]}
    complete = case["answerable"] and len(covered) == len(case["evidence"])
    return dict(diagnostic, id=case["id"], group=case["group"], complete=complete,
                retained_ids=[h["chunk_id"] for h in retained], covered_indices=sorted(covered))


def ratio(n, total):
    return dict(count=n, total=total, rate=n/total if total else None)


def summarize(decisions):
    accepted = [d for d in decisions if not d["rejected"]]
    passed = [d for d in accepted if d["group"] == "answerable"]

    def rejected(*groups):
        selected = [d for d in decisions if d["group"] in groups]
        return ratio(sum(d["rejected"] for d in selected), len(selected))

    return dict(false_rejection=rejected("answerable"), correct_rejection=rejected("insufficient", "unrelated"),
                insufficient=rejected("insufficient"), unrelated=rejected("unrelated"),
                incomplete_passed_answerable=ratio(sum(not d["complete"] for d in passed), len(passed)),
                incomplete_all_passed=ratio(sum(not d["complete"] for d in accepted), len(accepted)),
                estimated_chat_calls=len(accepted), questions=len(decisions))


def scan(rows, policy):
    table = []
    for threshold in GRIDS[policy]:
        decisions = [decision(r, ROUTES[policy], policy, threshold) for r in rows]
        table.append(dict(threshold=threshold, **summarize(decisions)))
    return table


def select(table, policy, cap=.05):
    # Most correct refusals, then fewest false refusals, then least restrictive grid point.
    feasible = [r for r in table if r["false_rejection"]["rate"] <= cap]
    return min(feasible, key=lambda r: (-r["correct_rejection"]["count"], r["false_rejection"]["count"],
                                        -r["threshold"] if policy == "dense_distance" else r["threshold"]))


def leave_one_out(rows, policy):
    """Refit on 69 rows per fold. This sensitivity check does not use a held-out test set."""
    decisions, thresholds = [], []
    for i, case in enumerate(rows):
        cutoff = select(scan(rows[:i] + rows[i+1:], policy), policy)["threshold"]
        decisions.append(decision(case, ROUTES[policy], policy, cutoff))
        thresholds.append(cutoff)
    return dict(summarize(decisions), thresholds=dict(Counter(thresholds)))


def run():
    rows, meta = load_inputs()
    sweeps = {policy: scan(rows, policy) for policy in GRIDS}
    chosen = {p: select(table, p)["threshold"] for p, table in sweeps.items()}
    tests = {
        "A": ("dense", "dense_distance", .65),
        "B": ("dense", "dense_distance", chosen["dense_distance"]),
        "C": ("rrf", "empty_only", None),
        "D": ("reranked", "rerank_logit", chosen["rerank_logit"]),
        "reranked_empty_only": ("reranked", "empty_only", None),
    }
    summary = dict(meta, split="dev", api_calls=0, groups={}, distributions=describe(rows),
                   false_rejection_cap=.05, tie_break="fewest_false_then_least_restrictive",
                   zero_false={p: select(t, p, 0) for p, t in sweeps.items()},
                   leave_one_out={p: leave_one_out(rows,p) for p in GRIDS})
    for name, (route, policy, cutoff) in tests.items():
        decisions = [decision(r, route, policy, cutoff) for r in rows]
        summary["groups"][name] = dict(summarize(decisions), route=route, policy=policy, threshold=cutoff)
        for row, d in zip(rows, decisions, strict=True):
            row.setdefault("decisions", {})[name] = d
    return summary, sweeps, rows


def main():
    summary, sweeps, rows = run()
    folder = ROOT / datetime.now(timezone.utc).strftime("rejection_dev_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(exist_ok=False)
    for file, value in (("summary.json", summary), ("thresholds.json", sweeps)):
        with (folder / file).open("x", encoding="utf8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with (folder / "results.jsonl").open("x", encoding="utf8") as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    print(folder.name)


if __name__ == "__main__":
    main()
