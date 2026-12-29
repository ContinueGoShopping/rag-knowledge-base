"""Offline analysis of saved top-K candidates. No model or storage clients."""
import json
import sys
from pathlib import Path

from .metrics import summarize


def analyze(rows, thresholds):
    if not rows or any(r["mode"] != "live" or r["split"] != "dev" for r in rows):
        raise ValueError("Expected live development results only")
    groups = {name: summarize([r for r in rows if r["type"] == name])
              for name in sorted({r["type"] for r in rows})}
    sweep = []
    for limit in thresholds:
        misses = correct = lost = 0
        recall = []
        for r in rows:
            kept = [c for c in r["candidates"] if c["score"] <= limit]
            if r["answerable"]:
                matches = {idx for c in kept for idx in c["evidence_indices"]}
                misses += not kept
                lost += bool(kept) and not matches
                recall.append(len(matches) / len(r["evidence"]))
            else:
                correct += not kept
        n, m = len(recall), len(rows) - len(recall)
        sweep.append(dict(threshold=limit, false_rejections=misses, correct_rejections=correct,
                          accepted_without_evidence=lost, false_rejection_rate=misses/n if n else None,
                          correct_rejection_rate=correct/m if m else None,
                          retained_recall_at_k=sum(recall)/n if n else None))
    return dict(by_type=groups, thresholds=sweep)


def main(folder):
    with (folder / "results.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    report = analyze(rows, [i/100 for i in range(30, 126, 5)])
    with (folder / "analysis.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
