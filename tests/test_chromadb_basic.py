from tempfile import TemporaryDirectory

import chromadb


def test_chromadb_basic():
    with TemporaryDirectory() as tmp:
        write_test_collection(tmp)


def write_test_collection(directory):
    with chromadb.PersistentClient(path=directory) as client:
        check_collection(client)


def check_collection(client):
    # 4. 获取或创建测试集合
    collection = client.get_or_create_collection(
        name="test_collection",
        embedding_function=None
    )

    print("Collection 创建成功")

    # 5. 准备测试数据
    ids = ["chunk_0", "chunk_1", "chunk_2"]

    documents = [
        "Python 是一种编程语言。",
        "FastAPI 是一个后端开发框架。",
        "RAG 是一种检索增强生成技术。"
    ]

    # 模拟三维向量
    embeddings = [
        [0.9, 0.1, 0.2],
        [0.8, 0.2, 0.3],
        [0.1, 0.9, 0.5]
    ]

    metadatas = [
        {"source": "python.pdf", "chunk_index": 0},
        {"source": "fastapi.pdf", "chunk_index": 1},
        {"source": "rag.pdf", "chunk_index": 2}
    ]

    # 6. 写入数据
    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("数据写入成功")

    # 7. 检查数据数量
    count = collection.count()

    print("当前数据数量：", count)

    assert count == 3

    # 8. 根据 ID 读取数据
    result = collection.get(
        ids=["chunk_0"],
        include=["documents", "metadatas", "embeddings"]
    )

    print("读取结果：")
    print("ID：", result["ids"])
    print("文本：", result["documents"])
    print("元数据：", result["metadatas"])
    print("向量：", result["embeddings"])

    # 9. 验证读取结果
    assert result["ids"] == ["chunk_0"]
    assert result["documents"][0] == documents[0]
    assert result["metadatas"][0]["source"] == "python.pdf"
    assert len(result["embeddings"][0]) == 3

    print("ChromaDB 基础测试通过！")


if __name__ == "__main__":
    test_chromadb_basic()
