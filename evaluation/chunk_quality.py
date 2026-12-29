"""Offline chunk analysis. No vector database, embedding client or model calls."""
import argparse
import json
from statistics import fmean

from app.services.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, indexable_chunks, validate_options
from .dataset import coverage_details, load_dataset
from .metrics import percentile

SHORT_LIMIT = 100


def build_chunks(documents, strategy="fixed", chunk_size=DEFAULT_SIZE, overlap=DEFAULT_OVERLAP):
    return [dict(c, doc_id=doc_id, id=f"{doc_id}_{c['chunk_index']}")
            for doc_id, text in documents.items()
            for c in indexable_chunks(text, chunk_size, overlap, strategy)]


def analyze_chunks(chunks, cases):
    lengths = [len(c["text"]) for c in chunks]
    details = list(coverage_details(cases, chunks))
    total = sum(row["total"] for row in details)
    cut = {row["id"]: row["missing"] for row in details if row["missing"]}
    split_cases = []
    for case in cases:
        for i in cut.get(case["id"], []):
            e = case["evidence"][i]
            crossing = [c["id"] for c in chunks if c["doc_id"] == e["doc_id"]
                        and c["start_char"] < e["end"] and c["end_char"] > e["start"]]
            split_cases.append(dict(question_id=case["id"], evidence_index=i,
                                    overlapping_chunks=crossing, **e))
    return {
        "chunks": len(chunks),
        "length": dict(min=min(lengths, default=None), max=max(lengths, default=None),
                       mean=fmean(lengths) if lengths else None,
                       p50=percentile(lengths, .5), p95=percentile(lengths, .95)),
        "shorter_than": SHORT_LIMIT, "short_count": sum(n < SHORT_LIMIT for n in lengths),
        "questions": len(cases), "answerable": len(details),
        "fully_covered_questions": len(details) - len(cut),
        "evidence_total": total, "evidence_covered": total - len(split_cases),
        "split_evidence": split_cases,
        "multi_now_single": [row["id"] for row in details if row["single_window"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    args = parser.parse_args()
    try:
        validate_options("recursive", args.chunk_size, args.overlap)
    except ValueError as exc:
        parser.error(str(exc))
    documents, cases, version = load_dataset()
    dev = [case for case in cases if case["split"] == "dev"]
    result = dict(split="dev", documents=len(documents), dataset_sha256=version, **vars(args))
    for strategy in ("fixed", "recursive"):
        chunks = build_chunks(documents, strategy, **vars(args))
        result[strategy] = analyze_chunks(chunks, dev)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
