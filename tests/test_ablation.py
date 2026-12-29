"""V2 isolation, audit trail and paid request accounting. No real embeddings."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from evaluation.ablation_cache import (DATA, DIM, VERSION, digest, plan, populate)
from evaluation.chunk_quality import build_chunks
from app.services.reranker import Reranker
from evaluation.comparison import comparison, dense
from evaluation.dataset import check_coverage, load_dataset


class AnnotationTests(unittest.TestCase):
    def test_only_recorded_edits_and_no_split_changes(self):
        original, prior, parent = load_dataset()
        docs, cases, version = load_dataset(DATA)
        history = json.loads((DATA / "revisions.json").read_bytes())
        self.assertEqual((parent, VERSION), (history["parent_sha256"], history["dataset_sha256"]))
        self.assertEqual(version, VERSION)
        self.assertEqual(original, docs)
        changes = {}
        for before, after in zip(prior, cases, strict=True):
            for key in ("id", "split", "group", "type", "document_ids", "answerable"):
                self.assertEqual(before[key], after[key])
            self.assertTrue(after["rule_validated"] and after["ai_generated"] and after["ai_reviewed"])
            self.assertIs(after["human_reviewed"], False)
            fields = {k: dict(before=v, after=after[k]) for k, v in before.items() if v != after[k]}
            if fields:
                changes[before["id"]] = fields
        self.assertEqual(changes, {r["id"]: r["changes"] for r in history["changes"]})
        self.assertEqual(len(changes), 12)
        self.assertEqual(sum(q["split"] == "dev" and "question" in changes.get(q["id"], {})
                             for q in cases), 5)
        check_coverage(cases, build_chunks(docs, "fixed", 500, 100))

    def test_test_split_blocked_before_search(self):
        with self.assertRaisesRegex(ValueError, "development"):
            dense([{"split": "test"}], [], {})
        with self.assertRaisesRegex(ValueError, "development"):
            comparison([{"split": "test"}], [], [], None)

    def test_gate_population_preserves_source_group(self):
        chunks = build_chunks({str(i): f"sample {i}" for i in range(5)})
        ranked = [dict(chunk_id=c["id"], raw_score=i / 10, rank=i + 1)
                  for i, c in enumerate(chunks)]
        query = dict(id="toy", question="sample", split="dev", group="same_source",
                     answerable=True, evidence=[dict(doc_id="0", start=0, end=1)])
        model = Mock()
        model.predict.return_value = [(0., 2, 2)] * 5
        _, records, _ = comparison([query], chunks, [{3: ranked[:3], 5: ranked}],
                                   Reranker(loader=lambda: model))
        self.assertEqual(records[0]["group"], "same_source")
        self.assertEqual(records[0]["rejection_group"], "answerable")
        self.assertTrue(records[0]["decisions"]["prior_logit"]["complete"])


class DeltaCacheTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "delta.jsonl"
        self.base = {digest("known"): [1.] * DIM}
        self.tasks = dict(queries={digest("new"): "new", digest("known"): "known"},
                          chunks={digest(f"text{i}"): f"text{i}" for i in range(9)},
                          other={digest("text0"): "text0"})
        self.fetch = Mock(side_effect=lambda texts: ([[.1] * DIM for _ in texts],
                                                    dict(total_tokens=len(texts))))

    def fill(self):
        populate(self.path, self.tasks, self.base, self.fetch)

    def test_exact_text_reuse_and_budget(self):
        self.fill()
        self.fill()
        self.assertEqual([len(c.args[0]) for c in self.fetch.call_args_list], [1, 8, 1])
        cache, pending, cost = plan(self.path, self.tasks, self.base)
        self.assertEqual((len(cache), pending, cost["spent"]), (11, [], 3))
        self.assertEqual(cost["groups"]["chunks"]["total_tokens"], 9)
        self.assertEqual(cost["groups"]["other"]["inputs"], 0)

    def test_budget_before_call_includes_failed_attempts(self):
        with patch("evaluation.ablation_cache.LIMIT", 2), self.assertRaisesRegex(ValueError, "budget"):
            self.fill()
        self.fetch.assert_not_called()
        with self.assertRaises(TimeoutError):
            populate(self.path, self.tasks, self.base, Mock(side_effect=TimeoutError))
        with patch("evaluation.ablation_cache.LIMIT", 3), self.assertRaisesRegex(ValueError, "budget"):
            self.fill()
        self.fetch.assert_not_called()
        self.fill()
        self.assertEqual(plan(self.path, self.tasks, self.base)[2]["spent"], 4)

    def test_cache_context_and_vector_checks(self):
        self.fill()
        events = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        for update in ({"split": "test"}, {"model": "other"}, {"dimensions": 3},
                       {"dataset_sha256": "wrong"}, {"keys": ["unknown"]}, {"vectors": [[0.] * DIM]}):
            with self.subTest(update=list(update)), self.assertRaises(ValueError):
                invalid = dict(events[1], **update)
                self.path.write_text(json.dumps(events[0]) + "\n" + json.dumps(invalid))
                plan(self.path, self.tasks, self.base)
