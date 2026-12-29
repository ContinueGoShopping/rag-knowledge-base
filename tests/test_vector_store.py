from tests.live import require_live

from app.api import documents

from app.services import document_lifecycle, embedding
from app.services.document_processor import process_document
from app.services.vector_store import managed_collection


def check_vector_store(filename: str):

    require_live()
    file_path = documents.get_uploaded_file_path(filename)

    if not file_path.is_file():
        raise FileNotFoundError("测试文件不存在")

    # 1. 文档解析、分块和向量化
    result = process_document(file_path)
    doc = document_lifecycle.register_legacy(file_path)
    options = dict(strategy="fixed", chunk_size=500, overlap=100)

    print("文件名称：", result["filename"])
    print("分块数量：", result["chunk_count"])

    # 2. 存入向量数据库
    storage_result = document_lifecycle.build(file_path.parent, doc["document_id"],
                                              doc["version_id"], options)

    print("存储结果：", storage_result)

    assert storage_result["status"] == "success"

    assert storage_result["stored_count"] == (0 if storage_result["reused"] else result["chunk_count"])

    # 3. 重新从数据库读取
    collection = managed_collection(embedding.EMBEDDING_MODEL, embedding.EMBEDDING_DIMENSIONS)

    first_chunk = result["chunks"][0]

    chunk_id = f"{storage_result['version_id']}_{first_chunk['chunk_index']}"

    saved_data = collection.get(
        ids=[chunk_id],
        include=["documents", "embeddings", "metadatas"]
    )

    # 4. 验证读取的数据
    assert len(saved_data["ids"]) == 1

    assert saved_data["documents"][0] == first_chunk["text"]

    assert saved_data["metadatas"][0]["source"] == storage_result["filename"]

    assert len(saved_data["embeddings"][0]) == 1024

    print("数据库读取成功")
    print("Chunk ID：", saved_data["ids"][0])
    print("向量维度：", len(saved_data["embeddings"][0]))

    # 5. 验证重复入库
    count_before = collection.count()

    assert document_lifecycle.build(file_path.parent, doc["document_id"],
                                    storage_result["version_id"], options)["reused"]

    count_after = collection.count()

    assert count_before == count_after

    print("重复写入测试通过")
    print("当前集合记录数：", count_after)

    print("真实文档向量存储测试通过！")


if __name__ == "__main__":
    import argparse
    require_live()
    parser = argparse.ArgumentParser()
    parser.add_argument("txt", help="TXT filename under the test uploads directory")
    parser.add_argument("pdf", help="PDF filename under the test uploads directory")
    args = parser.parse_args()
    check_vector_store(args.txt)
    check_vector_store(args.pdf)
