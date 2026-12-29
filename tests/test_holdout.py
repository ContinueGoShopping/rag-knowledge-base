"""Synthetic fixtures only. Never execute the independent benchmark in the test suite."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evaluation.holdout import batches, fill, query_cache
from evaluation.holdout_metrics import contrast, quantiles, visibility
from evaluation.metrics import Candidate, score_case


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "toy.jsonl"
        self.cases = [dict(id=str(i), question=f"toy {i}", split="test") for i in range(30)]
        self.fetch = Mock(side_effect=lambda texts: ([[.1]*1024 for t in texts], dict(inputs=len(texts))))

    def test_four_requests_only_and_cache_identity(self):
        with patch("builtins.print"):
            fill(self.path, self.cases, self.fetch)
            fill(self.path, self.cases, self.fetch)
        self.assertEqual([len(c.args[0]) for c in self.fetch.call_args_list], [8, 8, 8, 6])
        self.assertEqual(len(query_cache(self.path, self.cases)[0]), 30)
        self.cases[-1]["question"] = "modified"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            query_cache(self.path, self.cases)

    def test_attempt_is_spent_on_failure(self):
        with self.assertRaises(TimeoutError):
            fill(self.path, self.cases, Mock(side_effect=TimeoutError))
        with self.assertRaisesRegex(ValueError, "spent"):
            fill(self.path, self.cases, self.fetch)
        self.fetch.assert_not_called()

    def test_split_and_size_checked(self):
        for cases in [self.cases[:-1], self.cases + self.cases[:1], self.cases[:1] * 30,
                      [dict(self.cases[0], split="dev"), *self.cases[1:]]]:
            with self.assertRaises(ValueError):
                batches(cases)

    def test_rank_change_and_quantile(self):
        q = dict(id="toy", answerable=True, evidence=[dict(doc_id="a", start=0, end=1)])
        hits = [Candidate(d, 0, 1, 1., d) for d in "bcda"]
        old = score_case(q, hits, 3, lambda _: True)
        new = score_case(q, hits[::-1], 3, lambda _: True)
        self.assertEqual(contrast([old], [new])["improved"], [["toy", None, 1]])
        self.assertAlmostEqual(quantiles([1, 2, 3, 4])["p95"], 3.85)

    def test_truncation_audit_ignores_question_text(self):
        tok = Mock()
        tok.encode.side_effect = [Mock(ids=[0, 5, 2, 2, 6, 5, 2]), Mock(ids=[0, 5, 2, 2, 6, 2])]
        tok.decode.side_effect = ["文本 证据", "文本"]
        q = dict(question="证据", evidence=[dict(quote="证据"), dict(quote="文本")])
        h = dict(rerank_truncated=True, rerank_original_tokens=7, rerank_tokens=6, evidence_indices=[0, 1])
        self.assertEqual(visibility(tok, "fixture", q, dict(text="文本 证据"), h),
                         {"0": "cut", "1": "visible"})
