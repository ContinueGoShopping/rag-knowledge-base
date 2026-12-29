"""Blind import tests with a synthetic corpus. Never mark real cases as reviewed."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook

from evaluation.dataset import load_dataset
from evaluation.review import read_review, save_version
from evaluation.review_workbook import create_book


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        corpus = self.root / "corpus"
        corpus.mkdir()
        rows = []
        for key, split, question, quote in [
                ("toy", "dev", "样例有多长？", "长度三米。"),
                ("paper", "test", "测试纸张的颜色？", "纸张是红色。")]:
            (corpus / (key + ".txt")).write_text("样例\n" + quote + "附注。aaaa", encoding="utf8")
            rows.append(dict(id=key, question=question, split=split, group=key, answerable=True,
                             type="事实", reference=quote, document_ids=[key],
                             ai_generated=True, human_reviewed=False, evidence=[dict(doc_id=key, quote=quote)]))
        (self.root / "questions.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        self.data = load_dataset(self.root)
        self.book = create_book(self.data, dict(dataset_sha256=self.data[2], items={
            r["id"]: dict(flag=False, note="样例") for r in rows}))
        self.dev, self.test = self.book.worksheets[1:3]
        self.path = self.root / "sample.xlsx"
        self.versions = self.root / "versions"

    def publish(self):
        self.book.save(self.path)
        return save_version(self.path, self.versions, self.root)

    def test_roundtrip_and_pending(self):
        self.book.save(self.path)
        wb = load_workbook(self.path)
        self.assertEqual(len(wb.sheetnames), 5)
        self.assertEqual(wb.worksheets[1].freeze_panes, "D6")
        self.assertEqual(len(wb.worksheets[1].data_validations.dataValidation), 3)
        self.assertEqual(read_review(wb, self.data)["pending"], ["toy", "paper"])
        for status in ("未复核", "存在争议"):
            self.dev["G6"] = status
            self.test["G6"] = "通过"
            with self.assertRaisesRegex(ValueError, "未复核"):
                self.publish()
        self.assertFalse(self.versions.exists())

    def test_identity_and_structure(self):
        for key, value in [("B3", "old"), ("A6", "unknown"), ("A6", "paper"), ("E6", "改原文"),
                           ("G6", "猜测"), ("G6", "需要修改"), ("P6", "=1+1"), ("B5", "错列")]:
            old = self.dev[key].value
            self.dev[key] = value
            with self.assertRaises(ValueError, msg=key):
                read_review(self.book, self.data)
            self.dev[key] = old
        self.dev.append([c.value for c in self.dev[6]])
        with self.assertRaisesRegex(ValueError, "重复"):
            read_review(self.book, self.data)
        self.dev.delete_rows(6, 2)
        with self.assertRaisesRegex(ValueError, "缺失"):
            read_review(self.book, self.data)

    def test_corrections_require_unique_in_split_evidence(self):
        self.dev["G6"] = "需要修改"
        for text in ("toy｜不存在", "toy｜aaa", "bad｜样例", "toy", "paper｜纸张是红色。",
                     "toy｜附注。\ntoy｜附注。"):
            self.dev["O6"] = text
            with self.assertRaises(ValueError, msg=text):
                read_review(self.book, self.data)
        self.dev["G6"] = "通过"
        with self.assertRaisesRegex(ValueError, "冲突"):
            read_review(self.book, self.data)

    def test_answerability_requires_coherent_changes(self):
        self.dev["G6"] = "需要修改"
        self.dev["Q6"] = "不可回答"
        with self.assertRaises(ValueError):
            read_review(self.book, self.data)
        self.dev["R6"] = "不足"
        self.dev["M6"] = "玩具价格多少？"
        self.dev["N6"] = "仅有长度。"
        after = read_review(self.book, self.data)["records"][0]["after"]
        self.assertFalse(after["answerable"])
        self.assertEqual(after["evidence"], [])

    def test_new_version_is_separate_and_records_provenance(self):
        self.dev["G6"] = "需要修改"
        self.dev["O6"] = r"toy｜样例\n长度三米。"
        self.dev["N6"] = "三米。"
        self.dev["P6"] = "测试备注"
        self.test["G6"] = "通过"
        target = self.publish()
        report = json.loads((target / "revisions.json").read_bytes())
        self.assertEqual(report["parent_sha256"], self.data[2])
        self.assertEqual(report["records"][0]["note"], "测试备注")
        self.assertEqual(load_dataset(self.root), self.data)
        _, rows, version = load_dataset(target)
        self.assertEqual(version, target.name)
        self.assertNotEqual(version, self.data[2])
        self.assertTrue(all(r["human_reviewed"] and r["ai_generated"] for r in rows))
        self.assertEqual(rows[0]["evidence"][0]["start"], 0)
        with self.assertRaises(FileExistsError):
            self.publish()
