"""Create a blank human review workbook strictly from annotations, source texts and blind notes."""
import json
from math import ceil
from unicodedata import east_asian_width

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as col
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.hyperlink import Hyperlink

from .chunk_quality import build_chunks
from .dataset import check_coverage, load_dataset
from .review import ANSWERS, BOOK, DIRECTORY, FIRST, HEADER, SHEETS, STATUS, TYPES, original

HELP, INDEX, STATS = "操作说明", "原始语料索引", "复核进度统计"
NAVY, INK, TEAL, LINK = "153450", "213B51", "0D716C", "155CA1"
WHITE, PALE, SKY, INPUT, WARN = "FFFFFF", "F0F6FA", "E0F1F3", "FFF2CA", "FFE3D4"
STATES = ["FFF2CA", "D9F4E8", "FFE2CE", "EAE1FB"]


def fill(color):
    return PatternFill("solid", fgColor=color)


def put(ws, row, column, text, bg=WHITE, fg=INK, *, end=None, bold=False,
        size=10, link=None, center=False, formula=False):
    if end:
        ws.merge_cells(start_row=row, start_column=column, end_row=row, end_column=end)
    cell = ws.cell(row, column, text)
    if isinstance(text, str) and not formula:
        cell.data_type = "s"
    if link:
        sheet, dest = link
        cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'{sheet}'!{dest}", display=str(text))
    cell.fill = fill(bg)
    cell.font = Font(name="Microsoft YaHei", size=size, bold=bold, color=LINK if link else fg,
                     underline="single" if link else None)
    cell.alignment = Alignment(horizontal="center" if center else "left", vertical="center",
                               indent=0 if center else 1, wrap_text=True)
    return cell


def height(text, width):
    # Leave room for CJK glyphs, Latin word wrapping and explicit line breaks.
    lines = sum(max(1, ceil(sum(2 if east_asian_width(c) in "FWA" else 1 for c in line)
                            / ((width - 4) * .82))) for line in str(text).split("\n"))
    return 22 + 18 * lines


def layout(ws, widths, shade, freeze, zoom=85):
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = zoom
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.sheet_properties.tabColor = shade
    ws.freeze_panes = freeze
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[col(j)].width = w
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


def heading(ws, title, end):
    put(ws, 1, 1, title, NAVY, WHITE, size=16, bold=True, end=end)
    ws.row_dimensions[1].height = 41


def dropdown(ws, letter, last, choices):
    validation = DataValidation(type="list", formula1='"' + ",".join(choices) + '"',
                                allow_blank=letter != "G", showErrorMessage=True)
    validation.error = "请使用列表中的选项。"
    ws.add_data_validation(validation)
    area = f"{letter}{FIRST}:{letter}{last}"
    validation.add(area)
    if letter == "G":
        for label, bg in zip(STATUS, STATES):
            ws.conditional_formatting.add(area, CellIsRule(operator="equal", formula=[f'"{label}"'], fill=fill(bg)))


def sources(ws, docs):
    layout(ws, [21, 21, 82, 16, 16], TEAL, "B4")
    heading(ws, "原始语料   /   目录与全文", 5)
    put(ws, 2, 1, "点击文档 ID 跳到全文。按 Ctrl + F 查词，点击正文左侧文档 ID 返回目录。", SKY, end=5)
    ws.row_dimensions[2].height = 32
    for j, text in enumerate(["文档 ID", "范围 [起, 止)", "目录 / 规范化原文", "开发集", "测试集"], 1):
        put(ws, 3, j, text, NAVY, WHITE, bold=True)
    ws.row_dimensions[3].height = 26
    starts = {}
    row = len(docs) + 4
    for i, (name, text) in enumerate(docs.items(), 4):
        starts[name] = row
        put(ws, i, 1, name, SKY, link=(INDEX, f"A{row}"))
        put(ws, i, 2, f"{len(text)} 字符", PALE)
        put(ws, i, 3, text.splitlines()[0], PALE if i % 2 else WHITE, bold=True)
        ws.row_dimensions[i].height = 42
        start = 0
        while start < len(text):
            stop = min(len(text), start + 300)
            if stop < len(text):
                boundary = max(text.rfind(mark, start+130, stop) for mark in ("\n", "。", "."))
                if boundary != -1:
                    stop = boundary + 1
            bg = SKY if start == 0 else (PALE if row % 2 else WHITE)
            put(ws, row, 1, name + "\n↑ 目录", bg, link=(INDEX, f"A{i}"))
            put(ws, row, 2, f"[{start}, {stop})", bg)
            excerpt = text[start:stop]
            put(ws, row, 3, excerpt, bg)
            ws.row_dimensions[row].height = max(60, height(excerpt, 82))
            row += 1
            start = stop
    for i in range(4, row):
        for j, name in enumerate(SHEETS.values(), 4):
            put(ws, i, j, "返回" + name[:3], PALE, link=(name, "A1"), center=True, size=9)
    return starts


def contexts(q, docs, note):
    if not q["document_ids"]:
        return "打开语料目录", "核对全部文档主题，并用 Ctrl + F 搜查问题主体及别称。若能找到明确依据，请补引文并更正题型。"
    names = "\n".join(k + " · " + docs[k].splitlines()[0] for k in q["document_ids"])
    excerpts = []
    for e in q["evidence"]:
        key, start, stop = e["doc_id"], e["start"], e["end"]
        text = docs[key]
        if text[start:stop] != e["quote"]:
            raise ValueError(q["id"])
        excerpts.append(f"{key} [{start}, {stop})\n" + text[max(start-40, 0):start] +
                        "【" + e["quote"] + "】" + text[stop:stop+40])
    if not excerpts:
        key, = q["document_ids"]
        pos = docs[key].index(note["anchor"])
        lo, hi = max(0, pos-50), min(len(docs[key]), pos+95)
        excerpts.append(f"待查条款 {key} [{lo}, {hi})\n" + docs[key][lo:hi])
    return names, "\n\n".join(excerpts)


def review_sheet(ws, rows, docs, version, notes, starts, shade):
    widths = [20, 10, 36, 14, 32, 46, 19, 35, 66, 24, 16, 42, 38, 36, 54, 35, 18, 15, 24, 18]
    layout(ws, widths, shade, "D6", 75)
    heading(ws, f"{ws.title}    /    {len(rows)} 题", 4)
    for start, end, text in [(5, 6, "原始标注    /    请先独立核对"), (7, 7, "人工选择"),
                             (8, 12, "原文核对    /    规则与 AI 意见仅供参考"), (13, 20, "修订区    /    浅黄色字段可填")]:
        put(ws, 1, start, text, shade, WHITE, bold=True, size=11, end=end if start != end else None)
    put(ws, 2, 1, "操作说明", SKY, link=(HELP, "A1"))
    put(ws, 2, 2, "原始语料索引", SKY, end=3, link=(INDEX, "A1"))
    put(ws, 2, 4, "进度", SKY, link=(STATS, "A1"))
    put(ws, 2, 5, "G 列选结论，M 至 S 列按需填写。H 列打开全文，跨文档题点击 I 列进入第二份。", PALE, end=8)
    put(ws, 3, 1, "数据版本", PALE, bold=True)
    put(ws, 3, 2, version, PALE, end=5, size=9)
    put(ws, 3, 6, "证据位置按文档从 0 起计，含起点不含终点。空白修正字段沿用原值。", PALE, end=9)
    put(ws, 4, 1, "复核重点", SKY, bold=True)
    put(ws, 4, 2, "核对问题是否明确、答案是否越界、证据是否完整。无答案题须查相关条款及其他可能来源。", SKY, end=6)
    put(ws, 4, 7, "右侧查看上下文、规则及建议。可按 K 列筛选“建议核对”。", SKY, end=9)
    for r in (2, 3, 4, 5):
        ws.row_dimensions[r].height = 29
    for j, header in enumerate(HEADER, 1):
        editable = j == 7 or 13 <= j <= 19
        put(ws, 5, j, header, "925808" if editable else NAVY, WHITE, bold=True, center=True)
    for i, q in enumerate(rows, FIRST):
        note = notes[q["id"]]
        names, excerpt = contexts(q, docs, note)
        if q["answerable"]:
            check = f"唯一定位 {len(q['evidence'])} 条\n字符回切一致"
            if q["type"] == "跨段":
                check += "\n需多窗口"
        else:
            check = "标签结构一致\n需查证缺失依据"
        values = [*original(q), STATUS[0], names, excerpt, check,
                  "建议核对" if note["flag"] else "常规", note["note"], *([None] * 7),
                  "AI 生成" if q["ai_generated"] else "无 AI 标记"]
        links = {8: (INDEX, "A" + str(starts.get(next(iter(q["document_ids"]), ""), 4)))}
        if len(q["document_ids"]) > 1:
            links[9] = (INDEX, "A" + str(starts[q["document_ids"][1]]))
        ws.row_dimensions[i].height = max(92, *(height(v, w) for v, w in zip(values, widths, strict=True)))
        for j, value in enumerate(values, 1):
            edit = j == 7 or 13 <= j <= 19
            bg = INPUT if edit else PALE if i % 2 else WHITE
            if j in (11, 12) and note["flag"]:
                bg = WARN
            cell = put(ws, i, j, value, bg, LINK if edit else INK, link=links.get(j),
                       center=j in (2, 4, 7, 11, 17, 18, 20), bold=j in (1, 7, 11))
            if edit:
                cell.number_format = "@"
    last = FIRST + len(rows) - 1
    ws.auto_filter.ref = f"A5:T{last}"
    for letter, choices in [("G", STATUS), ("Q", ANSWERS), ("R", sorted(TYPES))]:
        dropdown(ws, letter, last, choices)


def progress(ws, groups):
    layout(ws, [20, 13, 14, 14, 16, 16, 17, 16], "38577B", "B5")
    heading(ws, "人工复核进度   /   按状态统计", 8)
    put(ws, 2, 1, "点击集合名称继续填写。确认率按“通过”和“需要修改”的题数计算，修正内容须另行校验。", SKY, end=8)
    ws.row_dimensions[2].height = 34
    for j, title in enumerate(["集合", "题数", *STATUS, "已确认", "确认率"], 1):
        put(ws, 4, j, title, NAVY, WHITE, bold=True, center=True)
    for i, (split, sheet) in enumerate(SHEETS.items(), 5):
        count = len(groups[split])
        put(ws, i, 1, sheet, PALE, link=(sheet, "A1"))
        put(ws, i, 2, count, PALE, center=True)
        for j, color in enumerate(STATES, 3):
            put(ws, i, j, f"=COUNTIF('{sheet}'!G{FIRST}:G{FIRST+count-1},{col(j)}$4)",
                color, center=True, formula=True)
    put(ws, 7, 1, "合计", TEAL, WHITE, bold=True)
    for j in range(2, 7):
        put(ws, 7, j, f"=SUM({col(j)}5:{col(j)}6)", TEAL, WHITE, center=True, formula=True)
    for i in (5, 6, 7):
        bg, fg = (TEAL, WHITE) if i == 7 else (PALE, INK)
        put(ws, i, 7, f"=SUM(D{i}:E{i})", bg, fg, formula=True, center=True)
        put(ws, i, 8, f"=G{i}/B{i}", bg, fg, formula=True, center=True, bold=True).number_format = "0%"
    for i in range(4, 8):
        ws.row_dimensions[i].height = 38
    put(ws, 9, 1, "发布前请处理全部争议，并校验题号、版本及引文。自动检查与 AI 辅助意见均不计入人工进度。", SKY, end=8)
    ws.row_dimensions[9].height = 42
    put(ws, 11, 1, "返回操作说明", PALE, link=(HELP, "A1"))
    ws.row_dimensions[11].height = 28


def instructions(ws, notes):
    layout(ws, [21, 30, 30, 30], NAVY, "A4", 90)
    heading(ws, "企业知识库   /   评测集人工复核", 4)
    put(ws, 2, 1, "仅依据问题和语料判断。黄色区域由您填写，原始标注与辅助意见留存供核对。", SKY, end=4)
    ws.row_dimensions[2].height = 34
    for j, name in enumerate([*SHEETS.values(), INDEX, STATS], 1):
        put(ws, 3, j, name, PALE, center=True, link=(name, "A1"), bold=True)
    ws.row_dimensions[3].height = 36
    lines = [
        ("复核范围", "按开发集、测试集分表独立核对。所有问题原为 AI 生成，用户人工复核初始为零。"),
        ("先看原文", "先读 C 至 F 列，检查适用条件、时限和例外。H 列跳至全文，I 列显示附近原文，【】标出引文。证据位置基于统一换行、去除首尾空白的原文。"),
        ("排查遗漏", "跨段题逐项验证是否真要多条证据。无答案题结合 E、I 列说明，到目录查同义词及相邻制度。没有引文不能证明缺少答案。"),
        ("自动规则", "已检查题号与题文重复、分组与来源隔离。J 列显示引文定位和固定窗口覆盖情况。字符相似度只能提示可能的近义重复。"),
        ("AI 辅助", f"K、L 列另列 AI 意见。{sum(v['flag'] for v in notes.values())} 题建议重点核对，其余题也请独立判断。辅助意见不自动写入人工结论。"),
        ("填写 G 列", "通过表示保留原标注。需要修改时请在 M 至 S 列填写完整新值，未改变的字段留空。存在争议时请在 P 列记录原因，待确认前不发布。"),
        ("修正证据 O", "每行填 文档ID｜连续原文，使用 Alt + Enter 分隔多条。请列出修改后全部证据，保留标点，不加引号、页码或位置。引文本身遇换行请写成 \\n。"),
        ("修正标签 Q–S", "改可回答性时同时改题型和答案或判断依据。改为可回答须填证据，改为无答案会清空原引文。不足题可在 S 列指定相关文档 ID，用逗号分隔。"),
        ("保存与核验", "按原格式另存 .xlsx。请勿改动 ID、原始栏、表名及版本。填写过长可双击行号下边界调整行高。保存后交回校验，原始数据保留，全部确认后才可另存新版。"),
    ]
    for i, (label, value) in enumerate(lines, 5):
        put(ws, i, 1, label, TEAL if i < 10 else "925808", WHITE, bold=True, center=True)
        put(ws, i, 2, value, PALE if i % 2 else WHITE, end=4)
        ws.row_dimensions[i].height = max(50, height(value, 90))


def create_book(dataset, notes):
    docs, cases, version = dataset
    if notes["dataset_sha256"] != version or set(notes["items"]) != {q["id"] for q in cases}:
        raise ValueError("Blind annotations do not match this dataset")
    if any(q["human_reviewed"] or not q["ai_generated"] for q in cases):
        raise ValueError("Expected unreviewed AI data")
    check_coverage(cases, build_chunks(docs, "fixed", 500, 100))
    groups = {k: [q for q in cases if q["split"] == k] for k in SHEETS}
    wb = Workbook()
    wb.active.title = HELP
    for title in [*SHEETS.values(), INDEX, STATS]:
        wb.create_sheet(title)
    starts = sources(wb[INDEX], docs)
    for split, title in SHEETS.items():
        review_sheet(wb[title], groups[split], docs, version, notes["items"], starts,
                     TEAL if split == "dev" else "534780")
    instructions(wb[HELP], notes["items"])
    progress(wb[STATS], groups)
    return wb


if __name__ == "__main__":
    notes = json.loads((DIRECTORY / "blind_review.json").read_bytes())
    book = create_book(load_dataset(), notes)
    with BOOK.open("xb") as file:
        book.save(file)
