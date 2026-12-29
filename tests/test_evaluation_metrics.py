import unittest

from evaluation.metrics import Candidate, evaluate, score_case, summarize


def case(name, *starts):
    spans = [dict(doc_id="doc", start=i, end=i + 5) for i in starts]
    return dict(question=name, answerable=bool(starts), evidence=spans)


def gate(item):
    return item.score <= .65


A = Candidate("doc", 0, 10, .65, "a")
B = Candidate("doc", 20, 30, .7, "b")
OTHER = Candidate("other", 0, 10, .2, "other")


class MetricsTests(unittest.TestCase):
    def test_hand_computed(self):
        qs = [case("partial", 0, 20), case("filtered", 20), case("miss", 0),
              case("empty"), case("noise")]
        results = {"partial": [OTHER, A, B], "filtered": [B], "miss": [],
                   "empty": [], "noise": [A]}
        # Durations 1, 2, 3, 4, 5 ms. At K=2 the third candidate is ignored.
        clock = iter([0, .001, 0, .002, 0, .003, 0, .004, 0, .005])
        rows, totals = evaluate(qs, lambda q, k: results[q], 2, gate, clock=clock.__next__)
        self.assertEqual(totals["before_filter"],
                         dict(recall_at_k=.5, hit_at_k=2/3, mrr_at_k=.5))
        self.assertEqual(totals["after_filter"],
                         dict(false_rejection_rate=2/3, correct_rejection_rate=.5,
                              retained_recall_at_k=1/6))
        self.assertEqual(totals["latency_ms"], dict(mean=3, p50=3, p95=4.8))
        self.assertEqual(rows[0]["failures"], ["partial_recall"])
        self.assertEqual(rows[1]["failures"], ["evidence_filtered", "false_rejection"])
        self.assertIsNone(rows[3]["recall"])
        self.assertEqual(rows[4]["failures"], ["false_acceptance"])

    def test_duplicate_spans_do_not_consume_ranks(self):
        alias = Candidate("doc", 0, 10, .65, "another-id")
        row = score_case(case("q", 0, 20), [A, alias, B], 2, gate)
        self.assertEqual(row["recall"], 1)
        self.assertEqual(row["retained_recall"], .5)
        self.assertEqual(len(row["candidates"]), 2)
        self.assertFalse(row["rejected"])

    def test_overlap_not_double_counted(self):
        other = Candidate("doc", 0, 9, .1, "overlap")
        row = score_case(case("q", 0, 20), [A, other], 2, gate)
        self.assertEqual(row["recall"], .5)
        self.assertEqual(row["hit"], 1)

    def test_one_span_covers_multiple_units(self):
        row = score_case(case("q", 0, 5), [A], 1, gate)
        self.assertEqual(row["recall"], 1)
        self.assertEqual(row["candidates"][0]["evidence_indices"], [0, 1])

    def test_partial_span_and_wrong_doc_do_not_match(self):
        row = score_case(case("q", 6), [A, OTHER], 2, gate)
        self.assertEqual(row["hit"], 0)
        self.assertIn("accepted_without_evidence", row["failures"])

    def test_empty_denominators(self):
        self.assertIsNone(summarize([])["latency_ms"]["p95"])
        rows, summary = evaluate([case("n")], lambda q, k: [], 1, gate)
        self.assertIsNone(summary["before_filter"]["mrr_at_k"])
        self.assertIsNone(summary["after_filter"]["false_rejection_rate"])
        self.assertTrue(rows[0]["rejected"])
        _, summary = evaluate([case("yes", 0)], lambda q, k: [], 1, gate)
        self.assertIsNone(summary["after_filter"]["correct_rejection_rate"])
        self.assertEqual(summary["before_filter"]["recall_at_k"], 0)

    def test_custom_gate_and_invalid_k(self):
        row = score_case(case("q", 20), [B], 1, lambda c: c.score >= .7)
        self.assertEqual(row["failures"], [])
        with self.assertRaises(ValueError):
            evaluate([], lambda q, k: [], 0, gate)
