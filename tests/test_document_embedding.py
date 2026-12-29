from tests.live import require_live

from app.api import documents

from app.services.document_processor import (
    process_document_with_embeddings
)
from app.services.embedding import EMBEDDING_DIMENSIONS


def check_document_embedding(filename: str):

    require_live()
    file_path = documents.get_uploaded_file_path(filename)

    if not file_path.is_file():
        raise FileNotFoundError("测试文件不存在")

    # 执行文档处理及向量化
    result = process_document_with_embeddings(file_path)

    chunks = result["chunks"]

    print("=" * 50)
    print("文件名称：", result["filename"])
    print("文件页数：", result["page_count"])
    print("字符数量：", result["char_count"])
    print("Chunk 数量：", result["chunk_count"])

    # 检查整体结果
    assert len(chunks) > 0
    assert len(chunks) == result["chunk_count"]

    # 逐个检查 Chunk
    for index, chunk in enumerate(chunks):

        assert chunk["chunk_index"] == index
        assert chunk["source"] == filename
        assert chunk["text"].strip()
        assert "embedding" in chunk
        assert len(chunk["embedding"]) == EMBEDDING_DIMENSIONS

        print("-" * 40)
        print("Chunk 编号：", chunk["chunk_index"])
        print("来源文件：", chunk["source"])
        print("文本预览：", chunk["text"][:30])
        print("向量维度：", len(chunk["embedding"]))
        print("向量前五个值：", chunk["embedding"][:5])

    print("文档向量化测试通过！")


if __name__ == "__main__":
    import argparse
    require_live()
    parser = argparse.ArgumentParser()
    parser.add_argument("txt", help="TXT filename under the test uploads directory")
    parser.add_argument("pdf", help="PDF filename under the test uploads directory")
    args = parser.parse_args()
    check_document_embedding(args.txt)
    check_document_embedding(args.pdf)
