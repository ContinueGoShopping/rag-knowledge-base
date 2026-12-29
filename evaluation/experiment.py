"""Single-writer development run log. Incomplete requests still spend budget."""
import json
from pathlib import Path

LIMIT = 100


class RunLog:
    def __init__(self, directory: Path, config):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "requests.jsonl"
        self.batches, self.queries = [], []
        self.attempts = 0
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                if json.loads(next(stream)) != config:
                    raise ValueError("Cannot resume with different data or parameters")
                for line in stream:
                    entry = json.loads(line)
                    if entry["event"] == "start":
                        self.attempts += 1
                    elif entry["event"] == "index":
                        self.batches.append(entry)
                    elif entry["event"] == "query":
                        self.queries.append(entry)
        else:
            with self.path.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(config, allow_nan=False) + "\n")

    def _append(self, record):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    def preflight(self, planned):
        remaining = planned - len(self.batches) - len(self.queries)
        if remaining < 0 or self.attempts + remaining > LIMIT:
            raise ValueError("Embedding request budget exceeded")

    def start(self):
        if self.attempts >= LIMIT:
            raise ValueError("Embedding request budget exhausted")
        self.attempts += 1
        self._append(dict(event="start", attempt=self.attempts))

    def save(self, event, usage, **data):
        record = dict(event=event, usage=usage, **data)
        self._append(record)
        (self.batches if event == "index" else self.queries).append(record)
        if self.attempts % 10 == 0:
            print(f"Embedding requests: {self.attempts}/{LIMIT}", flush=True)
