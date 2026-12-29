"""Run the synthetic enterprise retrieval benchmark. Defaults to offline dev only."""
import argparse
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.services.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, validate_options
from .dataset import load_dataset
from .experiment import RunLog

OUTPUT = Path(__file__).resolve().parents[1] / ".local_docs" / "evaluation"


def export(root, summary, rows, directory=None):
    if directory is None:
        directory = root / (summary["mode"] + "_" + uuid4().hex)
        directory.mkdir(parents=True, exist_ok=False)
    failures = [r for r in rows if r["failures"]]
    for name, records in (("results", rows), ("failures", failures)):
        with (directory / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(dict(row, mode=summary["mode"]), ensure_ascii=False,
                                        allow_nan=False) + "\n")
    with (directory / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(summary, failure_count=len(failures)), stream,
                  ensure_ascii=False, allow_nan=False, indent=2)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send synthetic texts to paid Zhipu Embedding")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--strategy", choices=["fixed", "recursive"], default="fixed")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--run-id", help="Stable name to resume an interrupted live dev run")
    args = parser.parse_args(argv)
    if args.live and args.split != "dev":
        parser.error("live queries are restricted to dev")
    if args.run_id and (not args.live or not re.fullmatch("[A-Za-z0-9_-]+", args.run_id)):
        parser.error("invalid live run name")
    if args.k < 1 or not math.isfinite(args.threshold) or args.threshold < 0:
        parser.error("k must be positive and threshold must be finite and nonnegative")

    try:
        validate_options(args.strategy, args.chunk_size, args.overlap)
    except ValueError as exc:
        parser.error(str(exc))
    options = dict(strategy=args.strategy, chunk_size=args.chunk_size, overlap=args.overlap)
    documents, cases, version = load_dataset()
    selected = [c for c in cases if args.split == "all" or c["split"] == args.split]
    if not selected:
        parser.error("empty split")
    os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
    if not args.live:
        os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    from .baseline import DEFAULT_BATCH_SIZE, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, run_baseline

    mode = "live" if args.live else "mock"
    directory = log = None
    if not args.live:
        print("MOCK ONLY: random vectors. Do not use these scores as retrieval quality.")
    else:
        directory = OUTPUT / ("live_" + (args.run_id or uuid4().hex))
        if (directory / "summary.json").exists():
            parser.error("run already finished")
        log = RunLog(directory, dict(dataset=version, split=args.split, k=args.k,
                                    threshold=args.threshold, model=EMBEDDING_MODEL,
                                    dimensions=EMBEDDING_DIMENSIONS, batch=DEFAULT_BATCH_SIZE,
                                    space="l2", **options))
    rows, report = run_baseline(documents, selected, k=args.k,
                                threshold=args.threshold, live=args.live, log=log, **options)
    summary = dict(report, mode=mode, split=args.split, dataset_sha256=version,
                   created_utc=datetime.now(timezone.utc).isoformat(),
                   synthetic=True, human_reviewed=all(c["human_reviewed"] for c in selected))
    directory = export(OUTPUT, summary, rows, directory)
    print(f"{mode}: {len(rows)} queries, {report['parameters']['chunks']} chunks, "
          f"{report['usage']['total']['api_calls']} embedding API calls")
    print(directory)
    if args.live:
        print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
