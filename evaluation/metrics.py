"""Evidence-level macro recall, first-hit metrics and retrieval-gate decisions."""
import math
from dataclasses import asdict, dataclass
from statistics import fmean
from time import perf_counter
from typing import Callable, Iterable


@dataclass(frozen=True)
class Candidate:
    doc_id: str
    start: int
    end: int
    score: float
    chunk_id: str


Search = Callable[[str, int], Iterable[Candidate]]
Gate = Callable[[Candidate], bool]


def covers(item, evidence):
    return (item.doc_id == evidence["doc_id"] and item.start <= evidence["start"]
            and item.end >= evidence["end"])


def score_case(case, candidates, k: int, accept: Gate):
    """Keep the first occurrence of each source span. Filter only after raw top K."""
    if k < 1:
        raise ValueError("k must be positive")
    seen, raw, retained = set(), set(), set()
    rows = []
    first_rank = None
    for item in candidates:
        key = (item.doc_id, item.start, item.end)
        if key in seen:
            continue
        if not math.isfinite(item.score) or item.start < 0 or item.start >= item.end:
            raise ValueError("Invalid candidate")
        seen.add(key)
        matches = [i for i, evidence in enumerate(case["evidence"]) if covers(item, evidence)]
        rank = len(rows) + 1
        if matches and first_rank is None:
            first_rank = rank
        raw.update(matches)
        keep = accept(item)
        if keep:
            retained.update(matches)
        rows.append(dict(asdict(item), rank=rank, evidence_indices=matches, kept=keep))
        if rank == k:
            break

    rejected = not any(r["kept"] for r in rows)
    n = len(case["evidence"])
    failures = []
    if n:
        if len(raw) < n:
            failures.append("partial_recall" if raw else "no_hit")
        if raw - retained:
            failures.append("evidence_filtered")
        if rejected:
            failures.append("false_rejection")
        elif not retained:
            failures.append("accepted_without_evidence")
    elif not rejected:
        failures.append("false_acceptance")
    return dict(case, candidates=rows, recall=len(raw)/n if n else None,
                hit=int(bool(raw)) if n else None,
                reciprocal_rank=(1/first_rank if first_rank else 0.0) if n else None,
                retained_recall=len(retained)/n if n else None,
                rejected=rejected, failures=failures)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered)-1) * fraction
    low = int(index)
    return ordered[low] + (ordered[math.ceil(index)] - ordered[low]) * (index-low)


def summarize(rows):
    positive = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    latency = [r["latency_ms"] for r in rows]

    def average(items, field):
        return fmean(r[field] for r in items) if items else None

    return {
        "questions": len(rows), "answerable": len(positive), "unanswerable": len(negative),
        "before_filter": {"recall_at_k": average(positive, "recall"),
                          "hit_at_k": average(positive, "hit"),
                          "mrr_at_k": average(positive, "reciprocal_rank")},
        "after_filter": {"false_rejection_rate": average(positive, "rejected"),
                         "correct_rejection_rate": average(negative, "rejected"),
                         "retained_recall_at_k": average(positive, "retained_recall")},
        "latency_ms": {"mean": average(rows, "latency_ms"),
                       "p50": percentile(latency, .50), "p95": percentile(latency, .95)},
    }


def evaluate(cases, search: Search, k: int, accept: Gate, clock=perf_counter):
    """Search returns unfiltered candidates in ranking order. Timing excludes scoring."""
    if k < 1:
        raise ValueError("k must be positive")
    rows = []
    for case in cases:
        start = clock()
        candidates = list(search(case["question"], k))
        elapsed = (clock() - start) * 1000
        row = score_case(case, candidates, k, accept)
        rows.append(dict(row, latency_ms=elapsed))
    return rows, summarize(rows)
