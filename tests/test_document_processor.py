from tempfile import TemporaryDirectory
from pathlib import Path

from app.services.document_processor import process_document


def test_process_txt_document():

    with TemporaryDirectory() as tmp:
        check_document(Path(tmp) / "data" / "test_document.txt")


def check_document(test_file):

    test_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    test_file.write_text(
        "A" * 1200,
        encoding="utf-8"
    )

    # 执行文档处理
    result = process_document(
        file_path=test_file,
        chunk_size=500,
        overlap=100
    )

    # 检查结果
    assert result["filename"] == "test_document.txt"
    assert result["char_count"] == 1200
    assert result["chunk_count"] == 3

    assert len(result["chunks"][0]["text"]) == 500
    assert len(result["chunks"][1]["text"]) == 500
    assert len(result["chunks"][2]["text"]) == 400

    assert result["chunks"][0]["source"] == "test_document.txt"

    print("Document processor test passed!")


if __name__ == "__main__":
    test_process_txt_document()
