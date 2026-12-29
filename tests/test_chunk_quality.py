import unittest
from unittest.mock import patch

from evaluation.baseline import run_baseline
from evaluation.chunk_quality import analyze_chunks, build_chunks
from evaluation.dataset import load_dataset


class QualityTests(unittest.TestCase):
    def test_default_equivalence(self):
        docs, cases, _ = load_dataset()
        dev = [q for q in cases if q["split"] == "dev"]
        fixed = build_chunks(docs)
        self.assertEqual(len(fixed), 105)
        for c in fixed:
            start = 400 * c["chunk_index"]
            self.assertEqual(c["start_char"], start)
            self.assertEqual(c["text"], docs[c["doc_id"]][start:start+500])
        for strategy in ("fixed", "recursive"):
            report = analyze_chunks(build_chunks(docs, strategy), dev)
            self.assertEqual(report["questions"], 70)
            self.assertEqual(report["evidence_total"], 74)
            self.assertEqual(report["evidence_covered"] + len(report["split_evidence"]), 74)

    @patch("evaluation.baseline.get_embedding_client", side_effect=AssertionError)
    @patch("chromadb.PersistentClient", side_effect=AssertionError)
    def test_split_evidence_remains_in_denominator(self, persistent, factory):
        docs = {"example": "12345。6789abcd"}
        cases = [dict(id="split", question="q", type="事实", split="dev", answerable=True,
                      evidence=[dict(doc_id="example", start=4, end=9, quote="5。678")])]
        rows, summary = run_baseline(docs, cases, k=3, threshold=.65, strategy="recursive",
                                     chunk_size=10, overlap=1)
        report = summary["chunk_quality"]
        self.assertEqual(summary["parameters"]["chunker"], "recursive")
        self.assertEqual(report["evidence_covered"], 0)
        self.assertEqual(report["short_count"], 2)
        self.assertEqual(report["split_evidence"][0]["overlapping_chunks"], ["example_0", "example_1"])
        self.assertEqual(summary["metrics"]["answerable"], 1)
        self.assertEqual(summary["metrics"]["before_filter"]["recall_at_k"], 0)
        self.assertIn("split_evidence", rows[0]["failures"])
        self.assertEqual(cases[0]["evidence"], rows[0]["evidence"])
        self.assertEqual(analyze_chunks(build_chunks(docs, "fixed", 10, 1), cases)["evidence_covered"], 1)
        factory.assert_not_called()
        persistent.assert_not_called()
