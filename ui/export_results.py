"""Export only synthetic case IDs, document offsets, scores and aggregate observations."""
import json
from pathlib import Path

from evaluation.dataset import load_dataset
from ui import DATASET

HERE = Path(__file__).resolve().parent



def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return map(json.loads, path.read_bytes().splitlines())


def compact(report):
    return {k: report[k] for k in ("recall_at_k", "hit_at_k", "mrr_at_k", "hit_at_1",
                                  "multi_complete", "multi_count", "evidence_covered", "evidence_total")}


def export():
    root = HERE.parent / ".local_docs" / "evaluation" / "v2"
    dev = root / Path(read(DATASET / "protocol.json")["run"]).name
    test = root / "holdout"
    a, b = read(dev / "summary.json"), read(test / "summary.json")
    docs, questions, version = load_dataset(DATASET)
    if not version == a["dataset_sha256"] == b["version"]:
        raise ValueError("Unexpected dataset")
    data = dict(version=version, cases={}, summaries={}, latency=b["timings_ms"],
                truncation=b["truncation"]["D"], costs=a["cost"]["groups"])
    metrics = {k: v["metrics"] for k, v in a["comparisons"].items()}
    for split in ("dev", "test"):
        sample = [q for q in questions if q["split"] == split]
        is_dev = split == "dev"

        def group(key):
            arm, name = key.split(".")
            return metrics[arm][name] if is_dev else b["groups"][key]

        def gate(arm, name):
            g = a["comparisons"][arm]["gates"][name] if is_dev else b["rejection"][arm+"."+name]
            return {k: g[k] for k in ("false_rejection", "correct_rejection", "insufficient",
                                      "unrelated", "estimated_chat_calls", "incomplete_passed_answerable")}

        data["summaries"][split] = dict(
            questions=len(sample), answerable=sum(q["answerable"] for q in sample),
            strategies=[compact(group(k)) for k in ("A.dense", "D.dense", "D.bm25", "D.rrf", "D.reranked")],
            chunks=[dict(compact(v["metrics"] if is_dev else b["groups"][k+".dense"]),
                         count=v["quality"]["chunks"]) for k, v in a["ablation"].items()],
            gates=[gate("A", "original"), gate("D", "hybrid_empty"), gate("D", "prior_logit")])
    times = {r["id"]: r["ms"] for r in rows(test / "observations.jsonl") if r["arm"] == "D"}
    chunks = {}
    for c in rows(dev / "chunks_D.jsonl"):
        start, end = c["start_char"], c["end_char"]
        if docs[c["doc_id"]][start:end] != c["text"]:
            raise ValueError("Chunk mismatch")
        chunks[c["id"]] = [c["doc_id"], start, end]
    data["chunks"] = chunks
    for record in [*rows(dev / "results_D.jsonl"), *(r for r in rows(test / "scored.jsonl") if r["arm"] == "D")]:
        cid = record["id"]
        results = {}
        for name in ("dense", "bm25", "rrf", "reranked"):
            results[name] = [{k: item[k] for k in ("chunk_id", "rank", "score", "rerank_truncated",
                             "pre_rerank_rank", "routes", "evidence_indices") if k in item}
                             for item in record["candidates"][name]]
        data["cases"][cid] = dict(candidates=results, timings=times.get(cid, {}),
                                 rejected=record["decisions"]["prior_logit"]["rejected"])
    if set(data["cases"]) != {q["id"] for q in questions}:
        raise ValueError("Incomplete case set")
    with (HERE / "results.json").open("x", encoding="utf8") as out:
        json.dump(data, out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    export()
