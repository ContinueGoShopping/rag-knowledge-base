"""Read a blind annotation workbook. No retrieval, model, or production data access."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook

from .dataset import ROOT, TYPES, load_dataset, validate

DIRECTORY = ROOT.parent / ".local_docs" / "evaluation" / "review"
BOOK = DIRECTORY / "评测集人工复核表.xlsx"
SHEETS = {"dev": "开发集复核", "test": "测试集复核"}
STATUS = ("未复核", "通过", "需要修改", "存在争议")
ANSWERS = ("不可回答", "可回答")
HEADER = ("问题 ID", "类型", "问题内容", "可回答性", "参考答案 / 判断依据", "标注证据 · 原文",
          "人工复核结论", "来源 / 查阅范围", "证据位置及上下文 / 待查条款", "自动规则校验",
          "AI 提示", "AI 辅助复核意见", "修正问题", "修正答案 / 判断依据", "修正证据 · 全部替换",
          "人工备注", "修正可回答性", "修正类型", "不足题相关文档 ID", "原始生成方式")
FIRST = 6


def original(q):
    evidence = "\n".join(e["doc_id"] + "｜" + e["quote"].replace("\n", r"\n") for e in q["evidence"])
    return (q["id"], q["type"], q["question"], ANSWERS[q["answerable"]], q["reference"],
            evidence or "无标注引文，须查原文")


def annotation(q):
    return dict(q, evidence=[dict(doc_id=e["doc_id"], quote=e["quote"]) for e in q["evidence"]])


def revise(q, edits):
    question, reference, evidence, _, answer, kind, related = edits
    issue = q["id"]
    if answer and answer not in ANSWERS or kind and kind not in TYPES:
        raise ValueError(f"{issue} 可回答性或题型无效")
    new = annotation(q)
    new.update(question=question or q["question"], reference=reference or q["reference"],
               type=kind or q["type"], answerable=answer == ANSWERS[1] if answer else q["answerable"])
    if new["answerable"] != q["answerable"] and not reference:
        raise ValueError(f"{issue} 改变可回答性须填写新答案或判断依据")
    if new["answerable"]:
        if related:
            raise ValueError(f"{issue} 可回答题的文档由引文确定")
        if evidence:
            new["evidence"] = []
            for line in evidence.splitlines():
                doc, _, quote = line.partition("｜" if "｜" in line else "|")
                if not doc.strip() or not quote.strip():
                    raise ValueError(f"{issue} 证据请逐行填写 文档ID｜原文")
                new["evidence"].append(dict(doc_id=doc.strip(), quote=quote.replace(r"\n", "\n")))
            new["document_ids"] = list(dict.fromkeys(e["doc_id"] for e in new["evidence"]))
    else:
        if evidence or (related and new["type"] != "不足"):
            raise ValueError(f"{issue} 无答案题不得填证据，仅不足题可指定相关文档")
        new["evidence"] = []
        if new["type"] == "无关":
            new["document_ids"] = []
        elif related:
            new["document_ids"] = [d.strip() for d in related.replace("，", ",").split(",")]
    return new


def read_review(book, dataset):
    docs, cases, version = dataset
    expected = {q["id"]: q for q in cases}
    records, counts = {}, Counter()
    for split, title in SHEETS.items():
        if title not in book.sheetnames:
            raise ValueError(f"缺失工作表 {title}")
        ws = book[title]
        if ws["B3"].value != version:
            raise ValueError(f"{title} 数据版本不匹配")
        if tuple(c.value for c in ws[FIRST - 1][:len(HEADER)]) != HEADER:
            raise ValueError(f"{title} 表头不匹配")
        for cells in ws.iter_rows(min_row=FIRST, max_col=len(HEADER)):
            if all(c.value is None for c in cells):
                continue
            if any(c.data_type in ("f", "e") or not isinstance(c.value, (str, type(None))) for c in cells):
                raise ValueError(f"{title} 第 {cells[0].row} 行仅接受文本")
            row = [c.value or "" for c in cells]
            qid = row[0]
            if qid in records:
                raise ValueError(f"重复 ID {qid}")
            q = expected.get(qid)
            if not q or q["split"] != split:
                raise ValueError(f"未知或跨集 ID {qid}")
            if tuple(row[:6]) != original(q):
                raise ValueError(f"{qid} 原始内容被改动，请使用修正列")
            state = row[6]
            if state not in STATUS:
                raise ValueError(f"{qid} 人工结论无效")
            edits = [v.strip() for v in row[12:19]]
            updated = revise(q, edits)
            if state == "通过" and any(edits[:3] + edits[4:]):
                raise ValueError(f"{qid} 通过与修改冲突")
            if state == "需要修改" and updated == annotation(q):
                raise ValueError(f"{qid} 需要填写实际修正内容")
            counts[state] += 1
            updated["human_reviewed"] = state in ("通过", "需要修改")
            records[qid] = dict(id=qid, split=split, status=state, note=edits[3],
                                before=annotation(q), after=updated)
    if missing := expected.keys() - records.keys():
        raise ValueError(f"缺失记录 {sorted(missing)}")
    ordered = [records[q["id"]] for q in cases]
    # Check corrections against canonical texts, including uniqueness and split ownership.
    validate(docs, [r["after"] for r in ordered])
    return dict(parent_sha256=version, counts={k: counts[k] for k in STATUS},
                pending=[r["id"] for r in ordered if not r["after"]["human_reviewed"]], records=ordered)


def save_version(path, root=DIRECTORY / "versions", dataset_root=ROOT):
    """Re-read and validate the exact file being archived. Publish a separate, loadable copy."""
    from io import BytesIO
    data = path.read_bytes()
    dataset = load_dataset(dataset_root)
    report = read_review(load_workbook(BytesIO(data), keep_links=False), dataset)
    if report["pending"]:
        raise ValueError("仍有未复核或存在争议的记录，不能发布")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temporary:
        folder = Path(temporary) / "dataset"
        corpus = folder / "corpus"
        corpus.mkdir(parents=True)
        for key, text in dataset[0].items():
            (corpus / (key + ".txt")).write_text(text, encoding="utf8", newline="\n")
        with (folder / "questions.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for r in report["records"]:
                stream.write(json.dumps(r["after"], ensure_ascii=False) + "\n")
        version = load_dataset(folder)[2]
        report.update(dataset_sha256=version, workbook_sha256=hashlib.sha256(data).hexdigest(),
                      created_utc=datetime.now(timezone.utc).isoformat())
        (folder / "revisions.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        target = root / version
        if target.exists():
            raise FileExistsError(target)
        folder.rename(target)
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=BOOK)
    parser.add_argument("--save-version", action="store_true", help="仅全部确认后写入独立新版本")
    args = parser.parse_args()
    try:
        if args.save_version:
            print(save_version(args.file))
        else:
            report = read_review(load_workbook(args.file, keep_links=False), load_dataset())
            print(report["counts"], "待确认", len(report["pending"]))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
