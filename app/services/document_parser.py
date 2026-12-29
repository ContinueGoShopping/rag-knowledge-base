from pathlib import Path

import pymupdf

from app.core.exceptions import DocumentError, ServiceError


def parse_pdf(file_path: Path) -> dict:
    """
    解析 PDF 文件，提取每一页的文本。
    """

    doc = pymupdf.open(file_path)

    try:
        if doc.needs_pass:
            raise DocumentError("PDF 需要密码")
        pages = []
        offset = 0

        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text")

            pages.append({
                "page_number": page_number,
                "start_char": offset,
                "end_char": offset + len(text),
                "text": text
            })
            # The join below inserts one extra LF even after a blank page.
            offset += len(text) + 1

        full_text = "\n".join(
            page["text"] for page in pages
        )

        return {
            "filename": file_path.name,
            "page_count": len(doc),
            "char_count": len(full_text),
            "text": full_text,
            "pages": pages
        }

    finally:
        doc.close()


def parse_txt(file_path: Path) -> dict:
    """
    解析 TXT 文件，读取文本内容。
    """

    text = file_path.read_text(
        encoding="utf-8-sig"
    )

    return {
        "filename": file_path.name,
        "page_count": None,
        "char_count": len(text),
        "text": text
    }


def parse_document(file_path: Path) -> dict:
    """
    根据文件扩展名选择解析方式。
    """

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        try:
            return parse_pdf(file_path)
        except pymupdf.FileDataError as exc:
            raise DocumentError("PDF 解析失败") from exc

    elif suffix == ".txt":
        try:
            return parse_txt(file_path)
        except UnicodeDecodeError as exc:
            raise ServiceError("INVALID_ENCODING") from exc

    else:
        raise ValueError("不支持的文件格式")
