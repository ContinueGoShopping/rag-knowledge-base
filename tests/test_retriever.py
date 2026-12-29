from tests.live import require_live, requires_live

from app.services.retriever import retrieve_chunks


@requires_live
def test_normal_retrieval():

    question = "总结论文应该采用什么模板，需要写多少页？"

    chunks = retrieve_chunks(question, top_k=3)

    assert len(chunks) == 3

    for chunk in chunks:

        assert "id" in chunk
        assert "text" in chunk
        assert "source" in chunk
        assert "chunk_index" in chunk
        assert "distance" in chunk

        assert isinstance(chunk["text"], str)
        assert isinstance(chunk["distance"], float)

        print("=" * 50)
        print("来源：", chunk["source"])
        print("分块编号：", chunk["chunk_index"])
        print("距离：", chunk["distance"])
        print("文本预览：", chunk["text"][:150])

    print("正常检索测试通过！")


@requires_live
def test_top_k():

    chunks = retrieve_chunks(
        "这个作业有什么要求？",
        top_k=2
    )

    assert len(chunks) == 2

    print("自定义 Top-K 测试通过！")


def test_invalid_question():

    for question in ["", "    ", None, 123]:

        try:
            retrieve_chunks(question)

        except ValueError:
            continue

        raise AssertionError(
            f"非法问题没有被拒绝：{question}"
        )

    print("非法问题测试通过！")


def test_invalid_top_k():

    for top_k in [0, -1, 1.5, "3", True]:

        try:
            retrieve_chunks(
                "测试问题",
                top_k=top_k
            )

        except ValueError:
            continue

        raise AssertionError(
            f"非法 top_k 没有被拒绝：{top_k}"
        )

    print("非法 Top-K 测试通过！")


if __name__ == "__main__":
    require_live()

    test_normal_retrieval()

    test_top_k()

    test_invalid_question()

    test_invalid_top_k()

    print("=" * 50)
    print("检索服务测试全部通过！")
