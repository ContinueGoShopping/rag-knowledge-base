import unittest
from collections import Counter
from copy import deepcopy

from evaluation.baseline import build_chunks
from evaluation.dataset import check_coverage, load_dataset, validate
from evaluation.metrics import Candidate, covers


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.cases, cls.version = load_dataset()

    def test_counts_and_provenance(self):
        self.assertEqual(len(self.docs), 30)
        self.assertEqual(len(build_chunks(self.docs)), 105)
        self.assertEqual(len(self.cases), 100)
        self.assertEqual(Counter(q["split"] for q in self.cases), {"dev": 70, "test": 30})
        self.assertEqual(Counter(q["type"] for q in self.cases),
                         {"事实": 14, "改写": 15, "编号": 17, "干扰": 16, "跨段": 19, "不足": 13, "无关": 6})
        self.assertTrue(all(q["ai_generated"] and not q["human_reviewed"] for q in self.cases))
        for split in ("dev", "test"):
            qs = [q for q in self.cases if q["split"] == split]
            self.assertEqual(sum(q["answerable"] for q in qs), {"dev":57, "test":24}[split])
            self.assertEqual(len({q["type"] for q in qs}), 7)

    def test_all_evidence_reachable_and_multichunk_genuine(self):
        chunks = [Candidate(c["doc_id"], c["start_char"], c["end_char"], .1, c["id"])
                  for c in build_chunks(self.docs)]
        for case in self.cases:
            with self.subTest(case=case["id"]):
                for e in case["evidence"]:
                    self.assertEqual(self.docs[e["doc_id"]][e["start"]:e["end"]], e["quote"])
                    self.assertTrue(any(covers(c, e) for c in chunks))
                if case["type"] == "跨段":
                    self.assertFalse(any(all(covers(c, e) for e in case["evidence"]) for c in chunks))

    def test_duplicate_question_or_id(self):
        a, b = self.cases[:2]
        for mutation in [dict(id=a["id"]), dict(question=" " + a["question"] + "！")]:
            with self.assertRaisesRegex(ValueError, "duplicate"):
                validate(self.docs, [a, dict(b, **mutation)])

    def test_group_and_document_leakage(self):
        a, b = self.cases[:2]
        for group in [a["group"], "another"]:
            with self.assertRaisesRegex(ValueError, "leakage"):
                validate(self.docs, [a, dict(b, group=group, split="test")])

    def test_missing_ambiguous_or_repeated_evidence(self):
        case = deepcopy(self.cases[0])
        e = case["evidence"][0]
        doc = e["doc_id"]
        for text in ["unrelated", e["quote"] * 2]:
            with self.assertRaisesRegex(ValueError, "quote"):
                validate({doc: text}, [case])
        case["evidence"].append(e)
        with self.assertRaisesRegex(ValueError, "repeated"):
            validate(self.docs, [case])

    def test_inconsistent_answerability(self):
        with self.assertRaisesRegex(ValueError, "labels"):
            validate(self.docs, [dict(self.cases[0], answerable=False)])

    def test_single_window_and_missing_coverage(self):
        q = next(q for q in self.cases if q["type"] == "跨段")
        with self.assertRaisesRegex(ValueError, "single-window"):
            check_coverage([q], [dict(doc_id=q["document_ids"][0], start_char=0, end_char=9999)])
        with self.assertRaisesRegex(ValueError, "unreachable"):
            check_coverage([q], [])

    def test_cross_split_paraphrase_and_quote(self):
        a = self.cases[0]
        b = dict(a, id="new", group="another", split="test", document_ids=["alias"],
                 evidence=[dict(a["evidence"][0], doc_id="alias")])
        docs = dict(self.docs, alias=self.docs[a["document_ids"][0]])
        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            validate(docs, [a, dict(b, question="请问" + a["question"])])
        with self.assertRaisesRegex(ValueError, "evidence leakage"):
            validate(docs, [a, dict(b, question="如何办理？")])
