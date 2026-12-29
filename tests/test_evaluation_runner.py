import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation import baseline
from evaluation.__main__ import main
from evaluation.dataset import load_dataset


class RunnerTests(unittest.TestCase):
    @patch.dict(os.environ)
    def test_default_offline_export(self):
        with (
            TemporaryDirectory() as directory,
            patch("evaluation.__main__.OUTPUT", Path(directory)),
            patch.object(baseline, "get_embedding_client", side_effect=AssertionError),
            patch("chromadb.PersistentClient", side_effect=AssertionError),
        ):
            main([])
            folder, = Path(directory).iterdir()
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["mode"], "mock")
            self.assertEqual(summary["split"], "dev")
            self.assertEqual(summary["parameters"]["distance"], "squared_l2")
            self.assertEqual(summary["dataset_sha256"], load_dataset()[2])
            self.assertEqual(summary["usage"]["total"]["api_calls"], 0)
            self.assertEqual(summary["usage"]["total"]["mock_calls"], 84)
            self.assertIsNone(summary["usage"]["total"]["total_tokens"])

            def read_rows(name):
                return [json.loads(line) for line in
                        (folder / name).read_text(encoding="utf-8").splitlines()]

            rows = read_rows("results.jsonl")
            self.assertEqual(len(rows), 70)
            self.assertTrue(all(r["mode"] == "mock" and len(r["candidates"]) == 3 for r in rows))
            self.assertEqual(read_rows("failures.jsonl"), [r for r in rows if r["failures"]])
            self.assertEqual(summary["failure_count"], sum(bool(r["failures"]) for r in rows))

    @patch("chromadb.PersistentClient", side_effect=AssertionError)
    @patch("evaluation.baseline.get_embedding_client")
    def test_mocked_sdk_usage(self, factory, persistent):
        def fake(**kwargs):
            response = baseline.mock_embeddings(**kwargs)
            response.usage = SimpleNamespace(prompt_tokens=7, total_tokens=7)
            return response

        create = factory.return_value.embeddings.create
        create.side_effect = fake
        docs, cases, _ = load_dataset()
        rows, report = baseline.run_baseline(docs, cases[:2], k=1, threshold=0, live=True)
        self.assertEqual(create.call_count, 16)
        self.assertEqual([len(call.kwargs["input"]) for call in create.call_args_list], [8]*13 + [1, 1, 1])
        self.assertEqual(report["usage"]["index"]["total_tokens"], 98)
        self.assertEqual(report["usage"]["queries"]["prompt_tokens"], 14)
        self.assertEqual(report["usage"]["total"]["total_tokens"], 112)
        self.assertEqual(rows[1]["embedding_usage"]["api_calls"], 1)
        self.assertEqual(report["usage"]["chat_calls"], 0)
        persistent.assert_not_called()

    def test_incomplete_usage_is_not_zero(self):
        client = baseline.Meter(Mock(side_effect=[
            SimpleNamespace(usage=SimpleNamespace(total_tokens=10)), SimpleNamespace()
        ]))
        for _ in range(2):
            client.create(input=["query"])
        self.assertEqual(client.calls[0]["total_tokens"], 10)
        total = baseline.usage_summary(client.calls, True)
        self.assertIsNone(total["total_tokens"])
        self.assertIsNone(total["prompt_tokens"])
        self.assertEqual(total["api_calls"], 2)

    def test_cleanup_after_failure(self):
        docs, cases, _ = load_dataset()
        db = baseline.chromadb.EphemeralClient()
        before = {c.name for c in db.list_collections()}
        with patch.object(baseline, "mock_embeddings", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                baseline.run_baseline(docs, cases[:1], k=3, threshold=.65)
        self.assertEqual(before, {c.name for c in db.list_collections()})
