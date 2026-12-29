"""Resolve quotes against canonical, stripped texts before any model call."""
import hashlib
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).parent
TYPES = {"事实", "改写", "编号", "干扰", "跨段", "不足", "无关"}


def validate(documents, cases):
    """Return annotated copies with zero-based, half-open character spans."""
    ids, questions, owners = set(), {}, {}
    resolved = []
    for case in cases:
        qid, split = case["id"], case["split"]
        group = case["group"]
        key = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", case["question"]).casefold())
        if not qid or qid in ids or not key or key in questions:
            raise ValueError(f"{qid}: missing or duplicate ID/question")
        ids.add(qid)
        for previous, previous_split in questions.items():
            if previous_split != split and SequenceMatcher(None, previous, key).ratio() >= .9:
                raise ValueError(f"{qid}: near-duplicate across splits")
        questions[key] = split
        if (not group or split not in {"dev", "test"} or case["type"] not in TYPES
                or not case["reference"].strip()
                or type(case["human_reviewed"]) is not bool or type(case["ai_generated"]) is not bool):
            raise ValueError(f"{qid}: invalid metadata")

        related = set(case["document_ids"])
        if not related <= documents.keys() or len(related) != len(case["document_ids"]):
            raise ValueError(f"{qid}: invalid document IDs")
        for item in [("group", group), *(("document", doc) for doc in related)]:
            if owners.setdefault(item, split) != split:
                raise ValueError(f"{qid}: split leakage")

        answerable = case["answerable"]
        if (answerable is not bool(case["evidence"])
                or answerable is not (case["type"] not in {"不足", "无关"})
                or bool(related) != (case["type"] != "无关")):
            raise ValueError(f"{qid}: inconsistent labels")
        spans = []
        for evidence in case["evidence"]:
            doc, quote = evidence["doc_id"], evidence["quote"]
            if (doc not in related or not quote.strip() or quote not in documents[doc]
                    or documents[doc].find(quote) != documents[doc].rfind(quote)):
                raise ValueError(f"{qid}: missing or ambiguous quote")
            normalized = re.sub(r"\s+", "", quote).casefold()
            if owners.setdefault(("quote", normalized), split) != split:
                raise ValueError(f"{qid}: evidence leakage")
            start = documents[doc].index(quote)
            span = dict(doc_id=doc, quote=quote, start=start, end=start + len(quote))
            if span in spans:
                raise ValueError(f"{qid}: repeated evidence")
            spans.append(span)
        if answerable and {e["doc_id"] for e in spans} != related:
            raise ValueError(f"{qid}: document without evidence")
        if case["type"] == "跨段" and len(spans) < 2:
            raise ValueError(f"{qid}: expected multiple evidence units")
        resolved.append(dict(case, evidence=spans))
    return resolved


def coverage_details(cases, chunks):
    """Report lost evidence without changing labels or removing any questions."""
    for case in cases:
        spans = case["evidence"]
        if not spans:
            continue
        matches = [{i for i, e in enumerate(spans)
                    if c["doc_id"] == e["doc_id"] and c["start_char"] <= e["start"]
                    and c["end_char"] >= e["end"]} for c in chunks]
        missing = sorted(set(range(len(spans))) - set().union(*matches))
        single = case["type"] == "跨段" and any(len(m) == len(spans) for m in matches)
        yield dict(id=case["id"], total=len(spans), missing=missing, single_window=single)


def check_coverage(cases, chunks):
    """Strict audit for the original dataset only, never a condition for scoring."""
    for detail in coverage_details(cases, chunks):
        if detail["missing"]:
            raise ValueError(f"{detail['id']}: unreachable evidence")
        if detail["single_window"]:
            raise ValueError(f"{detail['id']}: single-window evidence")


def load_dataset(root=ROOT):
    documents = {p.stem: p.read_text(encoding="utf-8").strip()
                 for p in sorted((root / "corpus").glob("*.txt"))}
    cases = [json.loads(line) for line in
             (root / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases or not documents or not all(documents.values()):
        raise ValueError("Empty corpus or questions")
    content = json.dumps([documents, cases], sort_keys=True, ensure_ascii=False)
    version = hashlib.sha256(content.encode()).hexdigest()
    return documents, validate(documents, cases), version
