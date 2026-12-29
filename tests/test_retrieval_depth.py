"""Offline cache accounting and checks for development-only depth replay."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from evaluation.query_vectors import DIM, digest, fill, query_plan
from evaluation.retrieval_depth import compare_top3, coverage, score


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "cache.jsonl"
        self.cases = [dict(id=str(i), question=f"模拟问题 {i}", split="dev") for i in range(70)]

    @staticmethod
    def response(texts):
        return [[1.] + [0.]*(DIM-1) for _ in texts], dict(total_tokens=len(texts))

    def test_batches_and_cache_reuse(self):
        fetch = Mock(side_effect=self.response)
        with unittest.mock.patch("builtins.print"):
            fill(self.path, self.cases, "version", fetch)
            fill(self.path, self.cases, "version", fetch)
        self.assertEqual([len(call.args[0]) for call in fetch.call_args_list], [8]*8+[6])
        _, cache, missing, used, plan = query_plan(self.path, self.cases, "version")
        self.assertEqual((len(cache), missing, used, plan), (70, [], 9, 0))
        first = json.loads(self.path.read_bytes().splitlines()[1])
        self.assertEqual(first["items"][0]["text_sha256"], digest(self.cases[0]["question"]))
        with self.assertRaises(ValueError):
            query_plan(self.path, self.cases, "other")
        self.cases[0]["question"] = "changed"
        with self.assertRaises(ValueError):
            query_plan(self.path, self.cases, "version")

    def test_failure_spends_budget_and_prevents_extra_request(self):
        fetch = Mock(side_effect=TimeoutError)
        with self.assertRaises(TimeoutError):
            fill(self.path, self.cases, "version", fetch)
        with self.assertRaisesRegex(ValueError, "budget"):
            fill(self.path, self.cases, "version", fetch)
        fetch.assert_called_once()

    def test_no_holdout_or_oversized_run(self):
        fetch = Mock()
        with self.assertRaises(ValueError):
            fill(self.path, [dict(self.cases[0], split="test")], "v", fetch)
        extra = [dict(id=str(i), question=str(i), split="dev") for i in range(70, 73)]
        with self.assertRaisesRegex(ValueError, "budget"):
            fill(self.path, self.cases+extra, "v", fetch)
        fetch.assert_not_called()

    def test_invalid_vector_is_not_cached(self):
        fetch = Mock(return_value=([[1.]], dict(total_tokens=1)))
        with self.assertRaises(ValueError):
            fill(self.path, self.cases[:1], "v", fetch)
        _, cached, missing, used, planned = query_plan(self.path, self.cases[:1], "v")
        self.assertEqual((cached, len(missing), used, planned), ({}, 1, 1, 1))


class CoverageTests(unittest.TestCase):
    def test_union_and_final_metrics_count_evidence_once(self):
        case = dict(answerable=True, evidence=[dict(doc_id="a", start=i, end=i+1) for i in (1, 10)])
        chunks = {str(i): dict(doc_id="a", start_char=i, end_char=i+2) for i in (0, 1, 4, 9)}
        hits = [dict(chunk_id=cid, raw_score=1) for cid in chunks]
        first = score(case, hits, chunks, 0)
        self.assertEqual(first["recall"], .5)
        self.assertEqual(coverage([first], 3)["covered"], 1)
        self.assertEqual(coverage([first], 5)["covered"], 2)
        other = score(dict(answerable=True, evidence=[dict(doc_id="b", start=0, end=1)]), [], {}, 0)
        result = coverage([first, other])
        self.assertEqual(result["fraction"], 2/3)
        self.assertEqual(result["macro_recall"], .5)
        self.assertEqual(result["fully_covered"], 1)

    def test_ranking_and_numeric_drift_are_measured_separately(self):
        prior = [dict(id="q", candidates=[dict(chunk_id=i, score=.5) for i in "abc"])]
        changed = [dict(chunk_id=i, raw_score=.51) for i in "abc"]
        audit = compare_top3(prior, [changed])
        self.assertEqual(audit["exact_rankings"], 1)
        self.assertAlmostEqual(audit["max_shared_score_delta"], .01)
        audit = compare_top3(prior, [changed[::-1]])
        self.assertEqual(audit["same_positions"], 1)
        self.assertEqual(audit["differences"][0]["id"], "q")
