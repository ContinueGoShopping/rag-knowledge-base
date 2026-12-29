import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import chromadb


def test_persistence():
    # A separate writer process must exit before the reader reopens the same temporary database.
    with TemporaryDirectory() as tmp:
        subprocess.run([
            sys.executable, "-B", "-c",
            "import sys; from tests.test_chromadb_basic import write_test_collection; "
            "write_test_collection(sys.argv[1])", tmp,
        ], cwd=Path(__file__).resolve().parents[1], check=True)
        with chromadb.PersistentClient(path=tmp) as client:
            check_persistence(client)


def check_persistence(client):
    collection = client.get_collection(
        name="test_collection",
        embedding_function=None
    )

    count = collection.count()

    print("重新打开数据库成功")
    print("已有数据数量：", count)

    assert count == 3

    result = collection.get(
        ids=["chunk_0"],
        include=["documents", "metadatas", "embeddings"]
    )

    assert result["documents"][0] == "Python 是一种编程语言。"
    assert result["metadatas"][0]["source"] == "python.pdf"
    assert len(result["embeddings"][0]) == 3

    print("持久化测试通过！")


if __name__ == "__main__":
    test_persistence()
