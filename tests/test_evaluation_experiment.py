import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import baseline
from evaluation.analysis import analyze
from evaluation.dataset import load_dataset
from evaluation.experiment import RunLog


class ExperimentTests(unittest.TestCase):
    @patch("evaluation.baseline.get_embedding_client", side_effect=AssertionError)
    def test_guard(self, factory):
        docs, cases, _ = load_dataset()
        for selected in ([next(c for c in cases if c["split"] == "test")], [cases[0]]*87):
            with self.assertRaises(ValueError):
                baseline.run_baseline(docs, selected, k=3, threshold=.65, live=True)
        factory.assert_not_called()

    def test_budget_after_failure(self):
        with TemporaryDirectory() as tmp:
            log = RunLog(Path(tmp), {})
            log.start()
            log = RunLog(Path(tmp), {})
            with self.assertRaises(ValueError):
                log.preflight(100)
            with self.assertRaises(ValueError):
                RunLog(Path(tmp), {"dataset": "different"})

    @patch("evaluation.baseline.get_embedding_client")
    def test_resume_no_duplicate_calls(self, factory):
        docs, cases, _ = load_dataset()
        subset = {"leave": docs["leave"]}
        request = factory.return_value.embeddings.create

        def fail_once(**kwargs):
            if request.call_count == 3:
                raise TimeoutError
            return baseline.mock_embeddings(**kwargs)

        request.side_effect = fail_once
        with TemporaryDirectory() as tmp:
            def run():
                return baseline.run_baseline(subset, cases[:2], k=3, threshold=.65, live=True,
                                             log=RunLog(Path(tmp), {}))
            with self.assertRaises(TimeoutError):
                run()
            rows, report = run()
            self.assertEqual(len(rows), 2)
            self.assertEqual(request.call_count, 4)
            self.assertEqual(report["usage"]["logical_attempts"], 4)
            self.assertEqual(report["usage"]["total"]["api_calls"], 3)
            self.assertEqual(run()[0], rows)
            self.assertEqual(request.call_count, 4)

    def test_offline_sweep(self):
        base = dict(mode="live", split="dev", latency_ms=1, failures=[], type="事实",
                    rejected=False, hit=1, recall=1, retained_recall=1, reciprocal_rank=1)
        rows = [dict(base, answerable=True, evidence=[{}],
                     candidates=[dict(score=.65, evidence_indices=[0])]),
                dict(base, answerable=False, evidence=[], type="不足",
                     candidates=[dict(score=.7, evidence_indices=[])])]
        result = analyze(rows, [.6, .65, .7])["thresholds"]
        self.assertEqual([r["false_rejections"] for r in result], [1, 0, 0])
        self.assertEqual([r["correct_rejections"] for r in result], [1, 1, 0])
        self.assertEqual(result[1]["retained_recall_at_k"], 1)
        with self.assertRaises(ValueError):
            analyze([dict(rows[0], mode="mock")], [.65])
